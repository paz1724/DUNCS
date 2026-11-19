import warnings

import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import scipy as sc

from src.system_model import SystemModel
from src.methods_pack.subspace_method import SubspaceMethod
from src.utils import *


class MUSIC(SubspaceMethod):
    """
    This is implementation of the MUSIC method for localization in Far and Near field environments.
    For Far field - only "angle" can be estimated
    For Near field - "angle", "range" and "angle, range" are the possible options.
    """

    def __init__(self, system_model: SystemModel, estimation_parameter: str,
                 maskpeak_temp: float = 0.05, maskpeak_norm_eps: float = 1e-30,
                 cell_size_frac: float = 0.025,
                 peak_min_sep_deg: float = 8.0):
        """Initialize the MUSIC estimator, build the search grid and smoothing cells.

        Args:
            system_model (SystemModel): Array geometry and field-type configuration.
            estimation_parameter (str): What to estimate; one of "angle", "range",
                or "angle, range".
            maskpeak_temp (float): Softmax temperature of the maskpeak soft-decision
                readout (default reproduces the historical 0.05 literal).
            maskpeak_norm_eps (float): Clamp floor for the per-window max
                normalization of the maskpeak readout (historical 1e-30 literal).
        """
        super().__init__(system_model)
        self.estimation_params = estimation_parameter
        self.maskpeak_temp = maskpeak_temp
        self.maskpeak_norm_eps = maskpeak_norm_eps
        # Soft-argmax half-window as a fraction of the grid. TRAINING reads the spectrum out with
        # this soft window while EVAL takes hard peaks, so the window decides what the CNN is
        # actually taught. The old 0.3 default spans +/-42 deg -- WIDER than any pair we score --
        # so for a 25-40 deg pair it covered BOTH sources and the gradient was never forced to
        # separate them; the CNN learned a covariance whose soft average is right while its MUSIC
        # nulls are not, which eval's hard peaks then read as garbage. Retrained head-to-head on
        # identical scenes (200/scenario), 0.025 (+/-3.5 deg) vs 0.3:
        #     multipath-15  MD 73.2% -> 0.5%   (RMS 5.17 -> 1.66)
        #     multipath-25  MD 63.2% -> 0.2%   (RMS 4.72 -> 1.39)
        #     reuse-15      MD  7.0% -> 1.2%;  single and reuse-25 unchanged
        # With 0.3 the learned model LOST to classical MUSIC on the raw covariance (73% vs 16% MD);
        # with 0.025 it beats it on every scenario. An earlier A/B concluded the wide window was
        # no worse -- that was measured before the covariance/readout bugs were fixed.
        self.cell_size_frac = cell_size_frac
        # Minimum angular separation enforced between the peaks returned for DIFFERENT sources.
        # Ranking local maxima by amplitude alone lets ONE lobe supply several of them: on this
        # 0.06 deg grid a coherent pair merges into a single broad, rippling lobe whose two
        # strongest ripples sit well under a degree apart, so both "sources" land on the same
        # target and the other is missed outright. Measured on multipath-25 that produced
        # estimates like [11.69, 12.31] for GT [10.1, 47.2] -- a 34.8 deg miss with 7 peaks
        # available. Independent pairs give two sharp, dominant lobes, so amplitude ranking
        # happens to separate them and reuse looked fine (0.8% MD) while multipath did not (74%).
        # Swept 0/2/4/8/12 deg (200 scenes each): multipath-25 MD 72.0/68.0/66.0/63.2/60.5 % and
        # collapse 51/26.5/24/22.5/21 %, with reuse UNCHANGED throughout. 12 deg scores marginally
        # best but 8 deg is the principled stopping point -- it stays under half the closest
        # separation the system claims to resolve (15 deg), so it cannot suppress a pair that is
        # genuinely resolvable, and it captures almost all of the benefit.
        self.peak_min_sep_deg = peak_min_sep_deg
        self.angels = None
        self.distances = None
        self.search_grid = None
        self.music_spectrum = None
        self.cell_size = None
        self.cell_size_angle = None
        self.cell_size_distance = None
        self.__define_grid_params()
        self.__init_cells()

        # if this is the music 2D case, the search grid is constant and can be calculated once.
        if self.system_model.params.field_type.startswith("Near"):
            if self.angels is not None and self.distances is not None:
                self.set_search_grid()
            elif self.angels is not None:  # Near field case with Far field inference
                self.__set_search_grid_far_field()
        else:
            self.set_search_grid()
        self.noise_subspace = None

    def forward(self, cov: torch.Tensor, number_of_sources: int, known_angles=None, known_distances=None,
                is_soft: bool = True):
        """

        Parameters
        ----------
        cov - the covariance tensor to preform the MUSIC one. size: BatchSizeX#SensorsX#Sensors
        known_angles - in case of "range" estimation for the Near-field, use the known angles to create the search grid.
        known_distances - same as "known_angles", but for "angle" estimation.
        is_soft - decide if using hard-decision(peak finder) or soft-decision(the approximated peak finder which is differentiable)

        Returns
        -------
        the returned value depends on the self.estimation_params:
            (self.estimation_params == "angle") - torch.Tensor with the predicted angles
            (self.estimation_params == "range") - torch.Tensor with the predicted ranges
            (self.estimation_params == "angle, range") - tuple, each one of the elements is torch.Tensor for the predicted param.
        """

        # ---- 1. Near-field range mode needs a per-batch search grid ----
        # In the far field the grid depends only on angle and is built once in __init__. For a
        # near-field RANGE estimate the grid also depends on the already-known angle, so it must be
        # rebuilt per batch; with several known angles this recurses once per source.
        M = number_of_sources
        # single param estimation: the search grid should be updated for each batch, else, it's the same search grid.
        if self.system_model.params.field_type.startswith("Near") and self.estimation_params == "range":
            if known_angles.shape[-1] == 1:
                self.set_search_grid(known_angles=known_angles, known_distances=known_distances)
            else:
                params = torch.zeros((cov.shape[0], M), dtype=torch.float64, device=device)
                for source in range(M):
                    params_source, _, _ = self.forward(cov, number_of_sources=M,
                                                       known_angles=known_angles[:, source][:, None],
                                                       is_soft=is_soft)
                    params[:, source] = params_source.squeeze()
                return params
        # ---- 2. Noise subspace ----
        # MUSIC uses the NOISE subspace, not the signal one: a steering vector at a true DoA is
        # orthogonal to it, so the projection nulls there.
        _, noise_subspace, source_estimation, eigen_regularization = self.subspace_separation(cov.to(torch.complex128), M)

        # ---- 3. Spectrum = reciprocal of that projection ----
        # ||E_n^H a(theta)||^2 is near zero at a source, so its reciprocal PEAKS there. The nulls
        # are far sharper than a beampattern, which is why MUSIC super-resolves -- and also why it
        # fails when coherence corrupts the subspace split.
        inverse_spectrum = self.get_inverse_spectrum(noise_subspace.to(device)).to(device)
        self.music_spectrum = 1 / inverse_spectrum

        # ---- 4. Read the peaks out ----
        params = self.peak_finder(M)
        return params, source_estimation, eigen_regularization

    def get_music_spectrum_from_noise_subspace(self, noise_subspace):
        """Compute and store the MUSIC spectrum as the reciprocal of the inverse spectrum.

        Args:
            noise_subspace (torch.Tensor): Noise-subspace eigenvectors, shape
                (BatchSize, #Sensors, #Sensors - #Sources).

        Returns:
            torch.Tensor: The MUSIC spectrum (1 / inverse spectrum).
        """
        inverse_spectrum = self.get_inverse_spectrum(noise_subspace.to(torch.complex128))
        self.music_spectrum = 1 / inverse_spectrum
        return self.music_spectrum

    def adjust_cell_size(self):
        """Shrink the soft-decision smoothing cell size(s) by ~5%, keeping them odd and bounded."""
        if self.estimation_params == "range":
            if self.cell_size > 1 or self.cell_size > int(self.distances.shape[0] * 0.02):
                self.cell_size = int(0.95 * self.cell_size)
                if self.cell_size % 2 == 0:
                    self.cell_size -= 1
        elif self.estimation_params == "angle, range":
            if self.cell_size_angle > 3:
                self.cell_size_angle = int(0.95 * self.cell_size_angle)
                if self.cell_size_angle % 2 == 0:
                    self.cell_size_angle -= 1
            if self.cell_size_distance > 3:
                self.cell_size_distance = int(0.95 * self.cell_size_distance)
                if self.cell_size_distance % 2 == 0:
                    self.cell_size_distance -= 1
        elif self.estimation_params == "angle":
            if self.cell_size > 1:
                self.cell_size = int(0.95 * self.cell_size)
                if self.cell_size % 2 == 0:
                    self.cell_size -= 1

    def get_inverse_spectrum(self, noise_subspace: torch.Tensor):
        """

        Parameters
        ----------
        noise_subspace - the noise related subspace vectors of size BatchSizex#SENSORSx(#SENSORS-#SOURCES)

        Returns
        -------
        in all cases it will return the inverse spectrum,
        in case of single param estimation it will be 1D inverse spectrum: BatchSizex(length_search_grid)
        in case of dual param estimation it will be 2D inverse spectrum:
                                                    BatchSizex(length_search_grid_angle)x(length_search_grid_distance)
        """
        # ---- Project every grid steering vector onto the noise subspace ----
        # The quantity is ||E_n^H a(theta)||: small at a true DoA (orthogonal), large elsewhere.
        # Each branch below computes the same thing for a different parameterization; only the
        # tensor layout differs, which is why the einsum subscripts change but the norm does not.

        # ---- FAR field: 1-D over angle ----
        if self.system_model.params.field_type.startswith("Far"):
            var1 = torch.einsum("an, bnm -> bam", self.search_grid.conj().transpose(0, 1)[:, :noise_subspace.shape[1]],
                                noise_subspace)
            inverse_spectrum = torch.norm(var1, dim=2)

        # ---- NEAR field: 2-D (angle x range), or 1-D with the other parameter known ----
        else:
            if self.estimation_params.startswith("angle, range"):
                var1 = torch.einsum("adk, bkl -> badl",
                                    torch.transpose(self.search_grid.conj(), 0, 2).transpose(0, 1)[:, :,
                                    :noise_subspace.shape[1]],
                                    noise_subspace)
                # get the norm value for each element in the batch.
                inverse_spectrum = torch.norm(var1, dim=-1) ** 2
            elif self.estimation_params.endswith("angle"):
                var1 = torch.einsum("an, nbm -> abm", self.search_grid.conj().transpose(0, 1),
                                    noise_subspace.transpose(0, 1))
                inverse_spectrum = torch.norm(var1, dim=2).T
            elif self.estimation_params.startswith("range"):
                var1 = torch.einsum("dbn, nbm -> bdm", self.search_grid.conj().transpose(0, 2),
                                    noise_subspace.transpose(0, 1))
                inverse_spectrum = torch.norm(var1, dim=2)
            else:
                raise ValueError(f"MUSIC.get_inverse_spectrum: unknown estimation param {self.estimation_params}")
        return inverse_spectrum

    def peak_finder(self, source_number: int = None):
        """

        Parameters
        ----------
        is_soft: this boolean paramter will determine wether to use derivative approxamtion of the peak_finder for
         the training stage.

        Returns
        -------
        the predicted param(torch.Tensor) or params(tuple)
        """
        # ---- Dispatch on what is being estimated ----
        # Far field is always a 1-D angle search; near field is 1-D or 2-D depending on which
        # parameters are unknown.
        if self.system_model.params.field_type.startswith("Far"):
            return self._peak_finder_1d(self.angels, source_number)
        else:
            if self.estimation_params.startswith("angle, range"):
                return self._peak_finder_2d(source_number)
            elif self.estimation_params.endswith("angle"):
                return self._peak_finder_1d(self.angels, source_number)
            elif self.estimation_params.startswith("range"):
                return self._peak_finder_1d(self.distances, source_number)

    def set_search_grid(self, known_angles: torch.Tensor = None, known_distances: torch.Tensor = None):
        """Build the steering-vector search grid for the configured field type.

        Args:
            known_angles (torch.Tensor, optional): Fixed angles for Near-field range estimation.
            known_distances (torch.Tensor, optional): Fixed distances for Near-field angle estimation.
        """
        if self.system_model.params.field_type.startswith("Far"):
            self.__set_search_grid_far_field()
        elif self.system_model.params.field_type.startswith("Near"):
            self.__set_search_grid_near_field(known_angles=known_angles, known_distances=known_distances)
        else:
            raise ValueError(f"MUSIC.set_search_grid: Unrecognized field type: {self.system_model.params.field_type}")

    def __set_search_grid_far_field(self):
        """Build the Far-field steering-vector search grid over the angle dictionary.

        Uses the recorded antenna-pattern manifold when available, otherwise constructs
        steering vectors from the (possibly sparse) array geometry. Stores the result in
        self.search_grid.
        """
        # Recorded-manifold dictionary: when a measured antenna pattern is loaded,
        # search the *recorded* steering matrix directly. No element positions /
        # spacing are needed — the recorded A is the calibrated manifold. This keeps
        # the estimation manifold matched to the data-generation manifold.
        if (not self.system_model.is_sparse_array
                and getattr(self.system_model.params, "antenna_pattern", False)
                and getattr(self.system_model, "pattern_data", None) is not None):
            theta_np = self.angels.detach().cpu().numpy()
            sv = np.asarray(self.system_model.steering_vec(theta_np))  # (N_elements, K_angles)
            # Unit columns, as Hof's cArray.Get_all_steering_vectors: a measured gain pattern
            # (||a|| 1.3..2.0 over +-70 deg) would otherwise weight ||E_n^H a|| by direction.
            sv = sv / np.linalg.norm(sv, axis=0, keepdims=True)
            self.search_grid = torch.as_tensor(sv, dtype=torch.complex128, device=device)
            return
        if self.system_model.is_sparse_array:
            # TODO: Support both virtual array ula segment, and the entire virtual array
            max_element = self.system_model.array.max()
            array = torch.arange(max_element + 1, dtype=torch.float64)[:, None].to(device)
            array_size = max_element + 1
        else:
            array = torch.Tensor(self.system_model.array[:, None]).to(torch.float64).to(device)
            array_size = self.system_model.params.N
        theta = self.angels[:, None]
        time_delay = torch.einsum("nm, na -> na",
                                  array,
                                  torch.sin(theta).repeat(1, array_size).T
                                  * self.system_model.dist_array_elems["NarrowBand"])
        self.search_grid = torch.exp(-2 * 1j * torch.pi * time_delay)

    def __set_search_grid_near_field(self, known_angles: torch.Tensor = None, known_distances: torch.Tensor = None):
        """Build the Near-field steering-vector search grid (Fresnel second-order phase model).

        Args:
            known_angles (torch.Tensor, optional): Fixed angles; if None, uses self.angels grid.
            known_distances (torch.Tensor, optional): Fixed distances; if None, uses self.distances grid.

        The resulting steering grid is stored in self.search_grid.
        """
        dist_array_elems = self.system_model.dist_array_elems["NarrowBand"]
        if known_angles is None:
            theta = self.angels[:, None]
        else:
            theta = known_angles.float()
            if len(theta.shape) == 1:
                theta = torch.atleast_1d(theta)[:, None].to(torch.float64)

        if known_distances is None:
            distances = self.distances[:, None].to(torch.float64)
        else:
            distances = known_distances.float()
            if len(distances.shape) == 1:
                distances = torch.atleast_1d(distances)[:, None]
        array = torch.Tensor(self.system_model.array[:, None]).to(torch.float64).to(device)
        array_square = torch.pow(array, 2).to(torch.float64)

        first_order = torch.einsum("nm, na -> na",
                                   array,
                                   torch.sin(theta).repeat(1, self.system_model.params.N).T * dist_array_elems)

        second_order = -0.5 * torch.div(torch.pow(torch.cos(theta) * dist_array_elems, 2), distances.T)
        second_order = second_order[:, :, None].repeat(1, 1, self.system_model.params.N)
        second_order = torch.einsum("nm, nda -> nda",
                                    array_square,
                                    torch.transpose(second_order, 2, 0)).transpose(1, 2)

        first_order = first_order[:, :, None].repeat(1, 1, second_order.shape[-1])

        time_delay = first_order + second_order

        self.search_grid = torch.exp(2 * -1j * torch.pi * time_delay)

    def plot_spectrum(self, highlight_corrdinates=None, batch: int = 0, method: str = "heatmap"):
        """Plot the MUSIC spectrum (1D for single-param, 3D/heatmap for angle-range).

        Args:
            highlight_corrdinates: Ground-truth coordinates to overlay on the plot.
            batch (int): Index of the batch element to plot.
            method (str): Plot style for the 2D case ("heatmap", "3D", or "slice").
        """
        if self.estimation_params == "angle, range":
            self._plot_3d_spectrum(highlight_corrdinates, batch, method)
        else:
            self._plot_1d_spectrum(highlight_corrdinates, batch)

    def _peak_finder_1d(self, search_space, source_number: int = None):
        """Find the top source_number peaks of the 1D MUSIC spectrum per batch element.

        Args:
            search_space (torch.Tensor): Candidate parameter grid (angles or distances).
            source_number (int, optional): Number of peaks to return; defaults to model M.

        Returns:
            torch.Tensor: Estimated parameters; hard-decision grid values when not training,
                otherwise differentiable soft-decision estimates of shape (batch, source_number).
        """
        # ---- 1. How many peaks to return ----
        if source_number is None:
            source_number = self.system_model.params.M
        if self.estimation_params == "range":
            source_number = 1  # for the range estimation, only one source is expected.

        # ---- 2. Per-sample peak selection ----
        # Looped rather than vectorized because find_peaks is a SciPy call on CPU; the batch is
        # small at eval and this path is not used in the training inner loop.
        batch_size = self.music_spectrum.shape[0]

        peaks = torch.zeros(batch_size, source_number, dtype=torch.int64, device=device)
        for batch in range(batch_size):
            music_spectrum = self.music_spectrum[batch].cpu().detach().numpy().squeeze()
            # Find spectrum peaks
            # 2a. All local maxima of this sample's spectrum.
            peaks_tmp = sc.signal.find_peaks(music_spectrum, threshold=0.0)[0]

            # 2b. Strongest first, then greedy with a minimum separation.
            # Strongest first, then take them GREEDILY subject to a minimum separation, so a
            # single broad lobe cannot supply two "sources" (see peak_min_sep_deg in __init__).
            sorted_peaks = peaks_tmp[np.argsort(music_spectrum[peaks_tmp])[::-1]]
            step = float(abs(search_space[1] - search_space[0])) if search_space.numel() > 1 else 0.0
            min_gap = int(round(np.deg2rad(self.peak_min_sep_deg) / step)) if step > 0 else 0
            keep = []
            for idx in sorted_peaks:
                if all(abs(int(idx) - k) >= min_gap for k in keep):
                    keep.append(int(idx))
                if len(keep) == source_number:
                    break
            if len(keep) < source_number:
                # Shortfall: rank the remaining GRID CELLS by SPECTRUM value, still honouring the
                # separation. The previous fallback ranked `search_space` itself -- i.e. the largest
                # ANGLES -- so any missing source was pinned at the grid edge (~+70 deg) regardless
                # of the data: a guaranteed miss rather than a best effort.
                warnings.warn("MUSIC._peak_finder_1d: fewer separated peaks than sources; "
                              "falling back to the strongest remaining grid cells.")
                for idx in np.argsort(music_spectrum)[::-1]:
                    if all(abs(int(idx) - k) >= min_gap for k in keep):
                        keep.append(int(idx))
                    if len(keep) == source_number:
                        break
            while len(keep) < source_number:               # degenerate grid; keep the shape valid
                keep.append(keep[-1] if keep else 0)
            peaks[batch] = torch.tensor(keep[:source_number], dtype=torch.int64, device=device)
        # ---- 3. Hard peaks at eval, soft-argmax while training ----
        # A grid index is a discrete choice with no gradient, so training instead returns a
        # differentiable soft-decision average around each peak (__maskpeak_1d). This train/eval
        # asymmetry is load-bearing: the width of that soft window decides what the network is
        # actually taught, and a too-wide window is what previously broke coherent pairs
        # (see cell_size_frac in __init__).
        if not self.training:
            # if the model is not in training mode, return the peaks
            return search_space[peaks]
        else:
            return self.__maskpeak_1d(peaks, search_space, source_number)

    def _peak_finder_2d(self, source_number: int = None):
        """Find the top source_number peaks of the 2D (angle x range) MUSIC spectrum per batch.

        Args:
            source_number (int, optional): Number of peaks to return; defaults to model M.

        Returns:
            tuple: (angles_pred, distances_pred) hard-decision grid values when not training,
                otherwise differentiable soft-decision (soft_row, soft_col) estimates.
        """
        if source_number is None:
            source_number = self.system_model.params.M
        batch_size = self.music_spectrum.shape[0]

        max_row = torch.zeros((batch_size, source_number)
                              , dtype=torch.int64, device=device)
        max_col = torch.zeros((batch_size, source_number)
                              , dtype=torch.int64, device=device)
        for batch in range(batch_size):
            music_spectrum = self.music_spectrum[batch].detach().cpu().numpy().squeeze()
            # Flatten the spectrum
            spectrum_flatten = music_spectrum.flatten()
            # Find spectrum peaks
            peaks = sc.signal.find_peaks(spectrum_flatten)[0]
            # Sort the peak by their amplitude
            sorted_peaks = peaks[np.argsort(spectrum_flatten[peaks])[::-1]]
            # convert the peaks to 2d indices
            original_idx = torch.from_numpy(np.column_stack(np.unravel_index(sorted_peaks, music_spectrum.shape))).T
            if source_number > 1:
                # pass
                original_idx = keep_far_enough_points(original_idx, source_number, 20)
            max_row[batch] = original_idx[0][0: source_number]
            max_col[batch] = original_idx[1][0: source_number]
        if not self.training:
            # if the model is not in training mode, return the peaks.
            angles_pred = self.angels[max_row]
            distances_pred = self.distances[max_col]
            return angles_pred, distances_pred
        else:
            return self.__maskpeak_2d(max_row, max_col, source_number)

    def __maskpeak_1d(self, peaks, search_space, source_number: int = None):
        """Compute differentiable soft-decision 1D estimates via softmax over cells around each peak.

        Args:
            peaks (torch.Tensor): Integer peak indices, shape (batch, source_number).
            search_space (torch.Tensor): Candidate parameter grid (angles or distances).
            source_number (int, optional): Number of sources/peaks.

        Returns:
            torch.Tensor: Soft-decision estimates of shape (batch, source_number).
        """
        batch_size = self.music_spectrum.shape[0]
        soft_decision = torch.zeros(batch_size, source_number, dtype=torch.float64, device=device)
        top_indxs = peaks.to(device)

        for source in range(source_number):
            cell_idx = (top_indxs[:, source][:, None]
                        - self.cell_size
                        + torch.arange(2 * self.cell_size + 1, dtype=torch.long, device=device))
            cell_idx %= self.music_spectrum.shape[1]
            cell_idx = cell_idx.reshape(batch_size, -1, 1)
            metrix_thr = torch.gather(self.music_spectrum.unsqueeze(-1).expand(-1, -1, cell_idx.size(-1)), 1,
                                      cell_idx).requires_grad_(True)
            # Scale-invariant tempered softmax: softmax over RAW spectrum values is scale-sensitive —
            # MUSIC's huge peaks saturate it (fine), but MVDR's small Capon values (range ~[0.02, 1])
            # make it near-UNIFORM, so the soft angle barely depends on the covariance and the readout
            # provides no training signal (the flat MVDR loss curve). Normalizing each window to its
            # max and applying temp=0.05 makes the readout scale-free and informative for both.
            metrix_thr = metrix_thr / metrix_thr.amax(dim=1, keepdim=True).clamp_min(self.maskpeak_norm_eps)
            soft_max = torch.softmax(metrix_thr / self.maskpeak_temp, dim=1)
            soft_decision[:, source][:, None] = torch.einsum("bms, bms -> bs", search_space[cell_idx], soft_max).to(
                device)

        return soft_decision

    def __maskpeak_2d(self, peaks_r, peaks_c, source_number):
        """Compute differentiable soft-decision 2D estimates via softmax over angle-range cells.

        Args:
            peaks_r (torch.Tensor): Integer row (angle) peak indices, shape (batch, source_number).
            peaks_c (torch.Tensor): Integer column (range) peak indices, shape (batch, source_number).
            source_number (int): Number of sources/peaks.

        Returns:
            tuple: (soft_row, soft_col) soft-decision angle and range estimates,
                each of shape (batch, source_number).
        """
        batch_size = self.music_spectrum.shape[0]
        soft_row = torch.zeros((batch_size, source_number), device=device)
        soft_col = torch.zeros((batch_size, source_number), device=device)

        for source in range(source_number):
            max_row_cell_idx = (peaks_r[:, source][:, None]
                                - self.cell_size_angle
                                + torch.arange(2 * self.cell_size_angle + 1, dtype=torch.int32, device=device))
            max_row_cell_idx %= self.music_spectrum.shape[1]
            max_row_cell_idx = max_row_cell_idx.reshape(batch_size, -1, 1)

            max_col_cell_idx = (peaks_c[:, source][:, None]
                                - self.cell_size_distance
                                + torch.arange(2 * self.cell_size_distance + 1, dtype=torch.int32, device=device))
            max_col_cell_idx %= self.music_spectrum.shape[2]
            max_col_cell_idx = max_col_cell_idx.reshape(batch_size, 1, -1)

            metrix_thr = self.music_spectrum.gather(1,
                                                    max_row_cell_idx.expand(-1, -1, self.music_spectrum.shape[2]))
            metrix_thr = metrix_thr.gather(2, max_col_cell_idx.repeat(1, max_row_cell_idx.shape[-2], 1))
            soft_max = torch.softmax(metrix_thr.view(batch_size, -1), dim=1).reshape(metrix_thr.shape)
            soft_row[:, source][:, None] = torch.einsum("bla, bad -> bl",
                                                        self.angels[max_row_cell_idx].transpose(1, 2),
                                                        torch.sum(soft_max, dim=2).unsqueeze(-1))
            soft_col[:, source][:, None] = torch.einsum("bmc, bcm -> bm",
                                                        self.distances[max_col_cell_idx],
                                                        torch.sum(soft_max, dim=1).unsqueeze(-1))

        return soft_row, soft_col

    def _init_spectrum(self, batch_size):
        """Allocate the zero-initialized MUSIC spectrum tensor for the given batch size.

        Args:
            batch_size (int): Number of samples in the batch.
        """
        if self.system_model.params.field_type == "Far":
            self.music_spectrum = torch.zeros(batch_size, len(self.angels))
        else:
            if self.estimation_params.startswith("angle, range"):
                self.music_spectrum = torch.zeros(batch_size, len(self.angels), len(self.distances))
            elif self.estimation_params.endswith("angle"):
                self.music_spectrum = torch.zeros(batch_size, len(self.angels))
            elif self.estimation_params.startswith("range"):
                self.music_spectrum = torch.zeros(batch_size, len(self.distances))

    def __define_grid_params(self):
        """Initialize the angle and/or distance search grids based on field type and estimation params.

        Raises:
            ValueError: If the system model field type is neither Far nor Near.
        """
        if self.system_model.params.field_type.startswith("Far"):
            # if it's the Far field case, need to init angles range.
            doa_range = np.deg2rad(self.system_model.params.doa_range)
            self.angels = torch.arange(doa_range[0], doa_range[1], torch.pi / 2880, device=device,
                                       dtype=torch.float64).requires_grad_(True).to(torch.float64)
        elif self.system_model.params.field_type.startswith("Near"):
            # if it's the Near field, there are 3 possabilities.
            fresnel = self.system_model.fresnel
            fraunhofer = self.system_model.fraunhofer
            if self.estimation_params.startswith("angle"):
                self.angels = torch.arange(-1 * torch.pi / 3, torch.pi / 3, torch.pi / 360,
                                           device=device).to(torch.float64)
                # self.angels = torch.from_numpy(np.arange(-np.pi / 2, np.pi / 2, np.pi / 90)).requires_grad_(True)
            if self.estimation_params.endswith("range"):
                self.distances = torch.arange(np.floor(fresnel), fraunhofer * 0.5, .5, device=device,
                                              dtype=torch.float64).requires_grad_(True)
        else:
            raise ValueError(f"MUSIC.__define_grid_params: Unrecognized field type for MUSIC class init stage,"
                             f" got {self.system_model.params.field_type} but only Far and Near are allowed.")

    def __init_cells(self):
        """Initialize the soft-decision smoothing cell size(s), forcing each to be odd."""
        if self.estimation_params == "range":
            self.cell_size = int(self.distances.shape[0] * 0.3)
        elif self.estimation_params == "angle":
            self.cell_size = max(1, int(self.angels.shape[0] * self.cell_size_frac))
        elif self.estimation_params == "angle, range":
            self.cell_size_angle = int(self.angels.shape[0] * 0.1)
            self.cell_size_distance = int(self.distances.shape[0] * 0.1)

        if self.cell_size is not None:
            if self.cell_size % 2 == 0:
                self.cell_size += 1
        if self.cell_size_angle is not None:
            if self.cell_size_angle % 2 == 0:
                self.cell_size_angle += 1
        if self.cell_size_distance is not None:
            if self.cell_size_distance % 2 == 0:
                self.cell_size_distance += 1

    def _plot_1d_spectrum(self, highlight_corrdinates, batch):
        """Plot the 1D MUSIC spectrum (angle or range) with optional ground-truth markers.

        Args:
            highlight_corrdinates: Ground-truth coordinates to overlay as dashed lines.
            batch (int): Index of the batch element to plot.
        """
        if self.estimation_params == "angle":
            x = np.rad2deg(self.angels.detach().cpu().numpy())
            x_label = "angle [deg]"
        elif self.estimation_params == "range":
            x = self.distances.detach().cpu().numpy()
            x_label = "distance [m]"
        else:
            raise ValueError(f"MUSIC._plot_1d_spectrum: No such option for param estimation.")
        y = self.music_spectrum[batch].detach().cpu().numpy()
        plt.figure()
        plt.plot(x, y.T, label="Music Spectrum")
        if highlight_corrdinates is not None:
            gt_cordinates = np.rad2deg(highlight_corrdinates[batch].detach().cpu().numpy())
            for idx, dot in enumerate(gt_cordinates):
                lbl = "Ground Truth" if idx == 0 else "_nolegend_"
                plt.vlines(dot, np.min(y), np.max(y), colors='r', linestyles='dashed', label=lbl)
        plt.title("MUSIC SPECTRUM")
        plt.grid()
        plt.ylabel("Spectrum power")
        plt.xlabel(x_label)
        plt.legend()
        plt.show()

    def _plot_3d_spectrum(self, highlight_coordinates, batch, method):
        """Plot the MUSIC 2D (angle x range) spectrum.

        Args:
            highlight_coordinates: Ground-truth coordinates to overlay on the plot.
            batch (int): Index of the batch element to plot.
            method (str): Rendering style: "3D" surface, "heatmap", or "slice".
        """
        if method == "3D":
            # Creating figure
            distances = self.distances.detach().cpu().numpy()
            angles = self.angels.detach().cpu().numpy()
            spectrum = self.music_spectrum[batch].detach().cpu().numpy()
            x, y = np.meshgrid(distances, np.rad2deg(angles))
            # Plotting the 3D surface
            fig = plt.figure()
            ax = fig.add_subplot(111, projection='3d')
            ax.plot_surface(x, y, 10 * np.log10(spectrum), cmap='viridis')

            if highlight_coordinates:
                highlight_coordinates = np.array(highlight_coordinates)
                ax.scatter(
                    highlight_coordinates[:, 0],
                    np.rad2deg(highlight_coordinates[:, 1]),
                    np.log1p(highlight_coordinates[:, 2]),
                    color='red',
                    s=50,
                    label='Ground Truth',
                    marker="x"
                )
            ax.set_title('MUSIC spectrum')
            ax.set_xlim(distances[0], distances[-1])
            ax.set_ylim(np.rad2deg(angles[0]), np.rad2deg(angles[-1]))
            # Adding labels
            ax.set_ylabel('Theta [deg]')
            ax.set_xlabel('Radius [m]')
            ax.set_zlabel('Power [dB]')
            plt.colorbar(ax.plot_surface(x, y, 10 * np.log10(spectrum), cmap='viridis'), shrink=0.5, aspect=5)

            if highlight_coordinates:
                ax.legend()  # Adding a legend

            # Display the plot
            plt.show()
        elif method == "heatmap":
            xmin, xmax = np.min(self.distances.cpu().detach().numpy()), np.max(self.distances.cpu().detach().numpy())
            ymin, ymax = np.min(self.angels.cpu().detach().numpy()), np.max(self.angels.cpu().detach().numpy())
            spectrum = self.music_spectrum[batch].cpu().detach().numpy()
            plt.imshow(spectrum, cmap="hot",
                       extent=[xmin, xmax, np.rad2deg(ymin), np.rad2deg(ymax)], origin='lower', aspect="auto")
            if highlight_coordinates is not None:
                for idx, dot in enumerate(highlight_coordinates):
                    x = self.distances.cpu().detach().numpy()[dot[1]]
                    y = np.rad2deg(self.angels.cpu().detach().numpy()[dot[0]])
                    plt.plot(x, y, label="Ground Truth", marker='o', markerfacecolor='none',
                             markeredgecolor='white', linestyle='-', color='white', markersize=10)
                    # plt.plot(x, y, marker='x', linestyle='', color='green', markersize=8)
                plt.legend()
            plt.colorbar()
            plt.title("MUSIC Spectrum heatmap")
            plt.xlabel("Distances [m]")
            plt.ylabel("Angles [deg]")

            plt.figaspect(2)
            plt.show()
        elif method == "slice":
            x = self.distances.detach().cpu().numpy()
            x_label = "distance [m]"
            y = self.music_spectrum[batch].detach().cpu().numpy()[highlight_coordinates[0]]
            plt.figure()
            plt.plot(x, y.T, label="Music Spectrum")
            if highlight_coordinates is not None:
                for idx, dot in enumerate(highlight_coordinates[1:]):
                    plt.vlines(dot, np.min(y), np.max(y), colors='r', linestyles='dashed', label=f"Ground Truth")
            plt.title(f"MUSIC SPECTRUM Slice at {torch.round(torch.rad2deg(self.angels[highlight_coordinates[0]]))}")
            plt.grid()
            plt.ylabel("Spectrum power")
            plt.xlabel(x_label)
            plt.legend()
            plt.show()

    def __str__(self):
        """Return a short string identifier including the estimation parameters."""
        return f"music_{self.estimation_params}"


def keep_far_enough_points(tensor, M, D):
    """Select up to M columns whose x-coordinates are at least D apart.

    Args:
        tensor (torch.Tensor): 2D index tensor where row 0 holds x-coordinates.
        M (int): Maximum number of columns to keep.
        D (float): Minimum required spacing in the x-coordinate between kept columns.

    Returns:
        torch.Tensor: The filtered subset of columns satisfying the spacing criterion.
    """
    # # Calculate pairwise distances between columns
    # distances = cdist(tensor.T, tensor.T, metric="euclidean")
    #
    # # Keep the first M columns as far enough points
    # selected_cols = []
    # for i in range(tensor.shape[1]):
    #     if len(selected_cols) >= M:
    #         break
    #     if all(distances[i, col] >= D for col in selected_cols):
    #         selected_cols.append(i)
    #
    # # Remove columns that are less than distance D from each other
    # filtered_tensor = tensor[:, selected_cols]
    # retrun filtered_tensor
    ##############################################
    # Extract x_coords (first dimension)
    x_coords = tensor[0, :]

    # Keep the first M columns that are far enough apart in x_coords
    selected_cols = []
    for i in range(tensor.shape[1]):
        if len(selected_cols) >= M:
            break
        if i == 0:
            selected_cols.append(i)
            continue
        if all(abs(x_coords[i] - x_coords[col]) >= D for col in selected_cols):
            selected_cols.append(i)

    # Select the columns that meet the distance criterion
    filtered_tensor = tensor[:, selected_cols]

    return filtered_tensor


class Filter(nn.Module):
    def __init__(self, min_cell_size, max_cell_size, number_of_filter=10):
        """Build a bank of fixed-size smoothing cells and a learnable linear combiner.

        Args:
            min_cell_size (int): Smallest cell half-width in the filter bank.
            max_cell_size (int): Largest cell half-width in the filter bank.
            number_of_filter (int): Number of cell sizes (filters) in the bank.
        """
        super(Filter, self).__init__()
        self.number_of_filters = number_of_filter
        self.cell_sizes = torch.linspace(min_cell_size, max_cell_size, number_of_filter).to(torch.int32).to(device)
        self.cell_bank = {}
        for cell_size in enumerate(self.cell_sizes.data):
            cell_size = cell_size[1]
            self.cell_bank[cell_size] = torch.arange(-cell_size, cell_size, 1, dtype=torch.long, device=device)
        self.fc = nn.Linear(self.number_of_filters, 1)
        self.fc.weight.data = torch.randn(1, number_of_filter) / 100 + (1 / number_of_filter)
        self.fc.weight.data = self.fc.weight.data.to(torch.float64)
        self.fc.bias.data = torch.Tensor([0])
        self.fc.bias.data = self.fc.bias.data.to(torch.float64)
        self.fc.bias.requires_grad_(False)
        self.relu = nn.ReLU()

    def forward(self, input, search_space):
        """Estimate a parameter per sample by combining soft-decision outputs over the cell bank.

        Args:
            input (torch.Tensor): MUSIC spectrum, shape (batch, grid_length).
            search_space (torch.Tensor): Candidate parameter grid (angles or distances).

        Returns:
            torch.Tensor: Non-negative estimated parameter per sample, shape (batch, 1).
        """
        peaks = torch.zeros(input.shape[0], 1).to(torch.int64)
        for batch in range(peaks.shape[0]):
            music_spectrum = input[batch].cpu().detach().numpy().squeeze()
            # Find spectrum peaks
            peaks_tmp = list(sc.signal.find_peaks(music_spectrum)[0])
            # Sort the peak by their amplitude
            peaks_tmp.sort(key=lambda x: music_spectrum[x], reverse=True)
            if len(peaks_tmp) == 0:
                peaks_tmp = torch.randint(search_space.shape[0], (1,))
            else:
                peaks_tmp = peaks_tmp[0]
            peaks[batch] = peaks_tmp
        top_1 = peaks
        output = torch.zeros(input.shape[0], self.number_of_filters).to(device).to(torch.float64)
        for idx, cell in enumerate(self.cell_bank.values()):
            tmp_cell = top_1 + cell
            tmp_cell %= input.shape[1]
            tmp_cell = tmp_cell.unsqueeze(-1)
            metrix_thr = torch.gather(input.unsqueeze(-1).expand(-1, -1, tmp_cell.size(-1)), 1, tmp_cell)
            soft_max = torch.softmax(metrix_thr, dim=1)
            output[:, idx] = torch.einsum("bkm, bkm -> bm", search_space[tmp_cell], soft_max).squeeze()
        output = self.fc(output)
        output = self.relu(output)
        self.clip_weights_values()
        return output

    def clip_weights_values(self):
        """Clip the combiner weights to [0.1, 1] and renormalize them to sum to one."""
        self.fc.weight.data = torch.clip(self.fc.weight.data, 0.1, 1)
        self.fc.weight.data /= torch.sum(self.fc.weight.data)


class MVDR(MUSIC):
    """Differentiable MVDR / Capon beamformer readout (P(θ) = 1 / aᴴ R⁻¹ a).

    Subclasses MUSIC to reuse the angle search grid and the differentiable soft peak-finder,
    but replaces the noise-subspace spectrum with the minimum-variance (Capon) spectrum, so it
    can serve as a SubspaceNet readout trained end-to-end on the learned covariance.
    """

    def __init__(self, system_model: SystemModel, estimation_parameter: str,
                 abs_loading: float = 1e-3, spectrum_eps: float = 1e-9,
                 sic_loading: float = 1e-3, sic_guard_deg: float = 6.0):
        """Initialize the MVDR readout (hoisted numeric defaults == historical literals).

        Args:
            system_model (SystemModel): Array geometry and field-type configuration.
            estimation_parameter (str): What to estimate (see MUSIC).
            abs_loading (float): Legacy absolute diagonal loading used when
                rel_loading is not set.
            spectrum_eps (float): Epsilon added to the Capon spectrum denominator.
            sic_loading (float): Relative diagonal loading of the deflated
                covariance in the SIC (sequential cancellation) branch.
            sic_guard_deg (float): SIC guard half-width (deg) masking source 1
                out of the second pick.
        """
        super().__init__(system_model, estimation_parameter)
        self.abs_loading = abs_loading
        self.spectrum_eps = spectrum_eps
        self.sic_loading = sic_loading
        self.sic_guard_deg = sic_guard_deg

    def forward(self, cov: torch.Tensor, number_of_sources: int, known_angles=None,
                known_distances=None, is_soft: bool = True):
        M = number_of_sources
        R = cov.to(torch.complex128)
        N = R.shape[-1]
        eye = torch.eye(N, dtype=torch.complex128, device=R.device)
        # Diagonal loading: rel_loading (if set) scales with the covariance power (trace/N) --
        # the principled form; None keeps the legacy absolute abs_loading (which over-loads
        # small-scale learned covariances -> blurred Capon spectrum -> merged close pairs).
        rel = getattr(self, "rel_loading", None)
        if rel is not None:
            pwr = torch.diagonal(R, dim1=-2, dim2=-1).real.mean(-1).clamp_min(1e-30)   # [B]
            load = (rel * pwr)[:, None, None] * eye
        else:
            load = self.abs_loading * eye
        Rinv = torch.linalg.solve(R + load, eye.expand(R.shape[0], N, N))          # [B,N,N]
        A = self.search_grid.to(torch.complex128).to(R.device)                    # [N,G]
        Aeff = A
        if getattr(self, "esb", False) and M >= 2:
            # Eigenspace-projected (ESB) Capon: under CORRELATED multipath the plain Capon weight
            # self-cancels the signal (the classic coherent-Capon failure -- sim reuse 34% vs MUSIC's
            # 9% on the SAME covariance). Projecting the steering onto the top-M signal subspace
            # before the inversion restores robustness while staying a beamformer readout.
            w_eig, V = torch.linalg.eigh(R)                                       # ascending
            Es = V[:, :, -M:]                                                     # [B,N,M]
            Ps = Es @ Es.conj().transpose(-2, -1)                                 # [B,N,N]
            Aeff = torch.einsum("bnm,mg->bng", Ps, A)                             # projected steering
            tmp = torch.einsum("bnm,bmg->bng", Rinv, Aeff)
            denom = torch.einsum("bng,bng->bg", Aeff.conj(), tmp).real
        else:
            tmp = torch.einsum("bnm,mg->bng", Rinv, A)                            # [B,N,G]
            denom = torch.einsum("ng,bng->bg", A.conj(), tmp).real                # [B,G] = aᴴR⁻¹a
        self.music_spectrum = 1.0 / (denom + self.spectrum_eps)                   # Capon spectrum
        if getattr(self, "sic", False) and M >= 2:
            # Sequential cancellation (CLEAN/SIC): Capon's beamwidth merges close pairs into one
            # peak, so the second source is missed. Find the strongest source, project it OUT of
            # the covariance (deflation), and run Capon again for the weaker one.
            th1 = self.peak_finder(1)                                              # [B,1] strongest source
            idx1 = torch.argmin((self.angels[None, :] - th1).abs(), dim=1)         # [B] nearest grid col
            a1 = A[:, idx1].transpose(0, 1)                                        # [B,N]
            nrm = (a1.conj() * a1).sum(-1, keepdim=True).real.clamp_min(1e-30)
            P = eye[None] - torch.einsum("bn,bm->bnm", a1, a1.conj()) / nrm[..., None].to(torch.complex128)
            R2 = P @ R @ P.conj().transpose(-2, -1)
            pwr2 = torch.diagonal(R2, dim1=-2, dim2=-1).real.mean(-1).clamp_min(1e-30)
            Rinv2 = torch.linalg.solve(R2 + (self.sic_loading * pwr2)[:, None, None] * eye,
                                       eye.expand(R.shape[0], N, N))
            den2 = torch.einsum("ng,bng->bg", A.conj(), torch.einsum("bnm,mg->bng", Rinv2, A)).real
            spec2 = 1.0 / (den2 + self.spectrum_eps)
            guard = (self.angels[None, :] - th1).abs() < np.deg2rad(self.sic_guard_deg)
            self.music_spectrum = spec2.masked_fill(guard, 0.0)                    # keep source 1 out of pick 2
            th2 = self.peak_finder(1)                                              # [B,1] second source
            params = torch.sort(torch.cat([th1, th2], dim=1), dim=1).values
            src_est = torch.full((R.shape[0],), int(M), device=R.device)
            return params, src_est, torch.tensor(0.0, device=R.device)
        params = self.peak_finder(M)
        src_est = torch.full((R.shape[0],), int(M), device=R.device)
        return params, src_est, torch.tensor(0.0, device=R.device)
