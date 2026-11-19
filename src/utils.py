"""Subspace-Net 
Details
----------
Name: utils.py
Authors: D. H. Shmuel
Created: 01/10/21
Edited: 17/03/23

Purpose:
--------
This script defines some helpful functions:
    * sum_of_diag: returns the some of each diagonal in a given matrix.
    * sum_of_diag_torch: returns the some of each diagonal in a given matrix, Pytorch oriented.
    * find_roots: solves polynomial equation defines by polynomial coefficients. 
    * find_roots_torch: solves polynomial equation defines by polynomial coefficients, Pytorch oriented.. 
    * set_unified_seed: Sets unified seed for all random attributed in the simulation.
    * get_k_angles: Retrieves the top-k angles from a prediction tensor.
    * get_k_peaks: Retrieves the top-k peaks (angles) from a prediction tensor using peak finding.
    * gram_diagonal_overload(self, Kx: torch.Tensor, eps: float): generates Hermitian and PSD (Positive Semi-Definite) matrix,
        using gram operation and diagonal loading.
"""

# Imports
from typing import Union, Tuple
from torch import Tensor
import numpy as np
import torch

torch.cuda.empty_cache()
import random
import scipy
import torch.nn as nn
import warnings

# Constants
R2D = 180 / np.pi
D2R = 1 / R2D
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
plot_styles = {
    'CCRB': {'color': 'r', 'linestyle': '-', 'marker': 'o', "markersize": 10},
    'DCDMUSIC': {'color': 'g', 'linestyle': '--', 'marker': 's', "markersize": 10},
    'TransMUSIC': {'color': 'b', 'linestyle': '-.', 'marker': 'd', "markersize": 10},
    '2D-MUSIC': {'color': 'c', 'linestyle': ':', 'marker': '^', "markersize": 10},
    '2D-MUSIC(SPS)': {'color': 'c', 'linestyle': ':', 'marker': '^', "markersize": 10},
    'SubspaceNet': {'color': 'y', 'linestyle': '--', 'marker': 'p', "markersize": 10},
    'esprit': {'color': 'm', 'linestyle': '-', 'marker': 'v', "markersize": 10},
    'esprit(SPS)': {'color': 'm', 'linestyle': '-', 'marker': 'v', "markersize": 10},
    'music': {'color': 'g', 'linestyle': '--', 'marker': 's', "markersize": 10},
    'music(SPS)': {'color': 'g', 'linestyle': '--', 'marker': 's', "markersize": 10},
}
# device = "cpu"
print("Running on device: ", device)


# Functions
# def sum_of_diag(matrix: np.ndarray) -> list:
def sum_of_diag(matrix: np.ndarray):
    """Calculates the sum of diagonals in a square matrix.

    Args:
        matrix (np.ndarray): Square matrix for which diagonals need to be summed.

    Returns:
        list: A list containing the sums of all diagonals in the matrix, from left to right.

    Raises:
        None

    Examples:
        >>> matrix = np.array([[1, 2, 3],
                               [4, 5, 6],
                               [7, 8, 9]])
        >>> sum_of_diag(matrix)
        [7, 12, 15, 8, 3]

    """
    diag_sum = []
    diag_index = np.linspace(
        -matrix.shape[0] + 1,
        matrix.shape[0] + 1,
        2 * matrix.shape[0] - 1,
        endpoint=False,
        dtype=int,
    )
    for idx in diag_index:
        diag_sum.append(np.sum(matrix.diagonal(idx)))
    return diag_sum


def sum_of_diags_torch(matrix: torch.Tensor):
    """Calculates the sum of diagonals in a square matrix.
    equivalent sum_of_diag, but support Pytorch.

    Args:
        matrix (torch.Tensor): Square matrix for which diagonals need to be summed.

    Returns:
        torch.Tensor: A list containing the sums of all diagonals in the matrix, from left to right.

    Raises:
        None

    Examples:
        >>> matrix = torch.tensor([[1, 2, 3],
                                    [4, 5, 6],
                                    [7, 8, 9]])
        >>> sum_of_diag(matrix)
            torch.tensor([7, 12, 15, 8, 3])
    """
    diag_sum = []
    diag_index = torch.linspace(-matrix.shape[0] + 1, matrix.shape[0] - 1, 2 * matrix.shape[0] - 1, dtype=torch.int)
    for idx in diag_index:
        diag_sum.append(torch.sum(torch.diagonal(matrix, idx)))
    return torch.stack(diag_sum, dim=0)


# def find_roots(coefficients: list) -> np.ndarray:
def find_roots(coefficients: list):
    """Finds the roots of a polynomial defined by its coefficients.

    Args:
        coefficients (list): List of polynomial coefficients in descending order of powers.

    Returns:
        np.ndarray: An array containing the roots of the polynomial.

    Raises:
        None

    Examples:
        >>> coefficients = [1, -5, 6]  # x^2 - 5x + 6
        >>> find_roots(coefficients)
        array([3., 2.])

    """
    coefficients = np.array(coefficients)
    A = np.diag(np.ones((len(coefficients) - 2,), coefficients.dtype), -1)
    if np.abs(coefficients[0]) == 0:
        A[0, :] = -coefficients[1:] / (coefficients[0] + 1e-9)
    else:
        A[0, :] = -coefficients[1:] / coefficients[0]
    roots = np.array(np.linalg.eigvals(A))
    return roots


def find_roots_torch(coefficients: torch.Tensor):
    """Finds the roots of a polynomial defined by its coefficients.
    equivalent to src.utils.find_roots, but support Pytorch.

    Args:
        coefficients (torch.Tensor): List of polynomial coefficients in descending order of powers.

    Returns:
        torch.Tensor: An array containing the roots of the polynomial.

    Raises:
        None

    Examples:
        >>> coefficients = torch.tensor([1, -5, 6])  # x^2 - 5x + 6
        >>> find_roots(coefficients)
        tensor([3., 2.])

    """
    A = torch.diag(torch.ones(len(coefficients) - 2, dtype=coefficients.dtype), -1)
    A[0, :] = -coefficients[1:] / coefficients[0]
    roots = torch.linalg.eigvals(A)
    return roots


def set_unified_seed(seed: int = 42):
    """
    Sets the seed value for random number generators in Python libraries.

    Args:
        seed (int): The seed value to set for the random number generators. Defaults to 42.

    Returns:
        None

    Raises:
        None

    Examples:
        >>> set_unified_seed(42)

    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(0)
    torch.cuda.manual_seed_all(0)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    if torch.cuda.is_available():
        torch.use_deterministic_algorithms(False)
    else:
        torch.use_deterministic_algorithms(True)


# def get_k_angles(grid_size: float, k: int, prediction: torch.Tensor) -> torch.Tensor:
def get_k_angles(grid_size: float, k: int, prediction: torch.Tensor):
    """
    Retrieves the top-k angles from a prediction tensor.

    Args:
        grid_size (float): The size of the angle grid (range) in degrees.
        k (int): The number of top angles to retrieve.
        prediction (torch.Tensor): The prediction tensor containing angle probabilities, sizeof equal to grid_size .

    Returns:
        torch.Tensor: A tensor containing the top-k angles in degrees.

    Raises:
        None

    Examples:
        >>> grid_size = 6
        >>> k = 3
        >>> prediction = torch.tensor([0.1, 0.3, 0.5, 0.2, 0.4, 0.6])
        >>> get_k_angles(grid_size, k, prediction)
        tensor([ 90., -18.,   54.])

    """
    angles_grid = torch.linspace(-90, 90, grid_size)
    doa_prediction = angles_grid[torch.topk(prediction.flatten(), k).indices]
    return doa_prediction


# def get_k_peaks(grid_size, k: int, prediction) -> torch.Tensor:
def get_k_peaks(grid_size: int, k: int, prediction: torch.Tensor):
    """
    Retrieves the top-k peaks (angles) from a prediction tensor using peak finding.

    Args:
        grid_size (int): The size of the angle grid (range) in degrees.
        k (int): The number of top peaks (angles) to retrieve.
        prediction (torch.Tensor): The prediction tensor containing the peak values.

    Returns:
        torch.Tensor: A tensor containing the top-k angles in degrees.

    Raises:
        None

    Examples:
        >>> grid_size = 6
        >>> k = 3
        >>> prediction = torch.tensor([0.1, 0.3, 0.5, 0.2, 0.4, 0.6])
        >>> get_k_angles(grid_size, k, prediction)
        tensor([ 90., -18.,   54.])

    """
    angels_grid = torch.linspace(-90, 90, grid_size)
    peaks, peaks_data = scipy.signal.find_peaks(
        prediction.detach().numpy().flatten(), prominence=0.05, height=0.01
    )
    peaks = peaks[np.argsort(peaks_data["peak_heights"])[::-1]]
    doa_prediction = angels_grid[peaks]
    while doa_prediction.shape[0] < k:
        doa_prediction = torch.cat(
            (
                doa_prediction,
                torch.Tensor(np.round(np.random.rand(1) * 180, decimals=2) - 90.00),
            ),
            0,
        )

    return doa_prediction[:k]


# def gram_diagonal_overload(Kx: torch.Tensor, eps: float) -> torch.Tensor:
def gram_diagonal_overload(Kx: torch.Tensor, eps: float, batch_size: int):
    """Multiply a matrix Kx with its Hermitian conjecture (gram matrix),
        and adds eps to the diagonal values of the matrix,
        ensuring a Hermitian and PSD (Positive Semi-Definite) matrix.

    Args:
    -----
        Kx (torch.Tensor): Complex matrix with shape [BS, N, N],
            where BS is the batch size and N is the matrix size.
        eps (float): Constant multiplier added to each diagonal element.
        batch_size(int): The number of batches

    Returns:
    --------
        torch.Tensor: Hermitian and PSD matrix with shape [BS, N, N].

    """
    # Insuring Tensor input
    if not isinstance(Kx, torch.Tensor):
        Kx = torch.tensor(Kx)

    # ---- K^H K + eps*I ----
    # A network emits an arbitrary complex matrix, which is neither Hermitian nor PSD -- and a
    # subspace method applied to one that is not would be meaningless (complex or negative
    # "powers"). The Gram product guarantees BOTH by construction for any K whatsoever, which is
    # what lets a classical eigendecomposition sit downstream of a CNN and still be trained through.
    # eps*I then keeps that eigendecomposition differentiable when eigenvalues cluster.
    Kx_garm = torch.matmul(torch.transpose(Kx.conj(), 1, 2), Kx)
    eps_addition = (eps * torch.diag(torch.ones(Kx_garm.shape[-1]))).to(device)
    Kx_Out = Kx_garm + eps_addition
    return Kx_Out


def calculate_covariance_tensor(sampels: torch.Tensor, method: str = "simple"):
    """Computes the (empirical) spatial covariance matrix for a batch of signal samples.

    Args:
        sampels (torch.Tensor): Complex signal samples, shape [N, T] (single) or
            [BS, N, T] (batched), where N is sensors and T is snapshots.
        method (str): Covariance estimator. "simple"/"sample" for the sample
            covariance, "sps" for spatial-smoothing covariance.

    Returns:
        torch.Tensor: Covariance tensor, shape [BS, N, N] (or [1, N, N] for "sps").
    """
    if method in ["simple", "sample"]:
        if sampels.dim() == 2:
            Rx = torch.cov(sampels)[None, :, :]
        elif sampels.dim() == 3:
            Rx = torch.stack([torch.cov(sampels[i, :, :]) for i in range(sampels.shape[0])])

    elif method == "sps":
        Rx = _spatial_smoothing_covariance(sampels)[None, :, :]
    else:
        raise ValueError(f"calculate_covariance_tensor: method {method} is not recognized for covariance calculation.")

    return Rx


def _spatial_smoothing_covariance(sampels: torch.Tensor):
    """
    Calculates the covariance matrix using spatial smoothing technique.

    Args:
    -----
        X (np.ndarray): Input samples matrix.

    Returns:
    --------
        covariance_mat (np.ndarray): Covariance matrix.
    """

    # ---- Average covariances over overlapping sub-arrays ----
    # The classical fix for COHERENT sources. Two fully correlated sources make the source
    # covariance rank-1, so MUSIC/ESPRIT cannot separate them. Each shifted sub-array sees the pair
    # with a different relative phase, so averaging their covariances restores rank -- at the cost
    # of aperture, since each sub-array is smaller than the full array.
    X = sampels.squeeze()
    N = X.shape[0]
    # Define the sub-arrays size
    sub_array_size = int(N / 2) + 1
    # Define the number of sub-arrays
    number_of_sub_arrays = N - sub_array_size + 1
    # Initialize covariance matrix
    covariance_mat = torch.zeros((sub_array_size, sub_array_size), dtype=torch.complex128)

    for j in range(number_of_sub_arrays):
        # Run over all sub-arrays
        x_sub = X[j: j + sub_array_size, :]
        # Calculate sample covariance matrix for each sub-array
        sub_covariance = torch.cov(x_sub)
        # Aggregate sub-arrays covariances
        covariance_mat += sub_covariance / number_of_sub_arrays
    # Divide overall matrix by the number of sources
    return covariance_mat


def parse_loss_results_for_plotting(loss_results: dict):
    """Restructures nested loss results into a per-method dict for plotting.

    Args:
        loss_results (dict): Nested results keyed test -> method -> {"Overall", "Accuracy"}.

    Returns:
        tuple: (plt_res, plt_acc) where plt_res maps method ->
            {"Overall": list, optionally "Accuracy": list}, and plt_acc (bool)
            indicates whether any accuracy values were present.
    """
    plt_res = {}
    plt_acc = False
    for test, results in loss_results.items():
        for method, loss_ in results.items():
            if plt_res.get(method) is None:
                plt_res[method] = {"Overall": []}
            plt_res[method]["Overall"].append(loss_["Overall"])
            if loss_.get("Accuracy") is not None:
                if "Accuracy" not in plt_res[method].keys():
                    plt_res[method]["Accuracy"] = []
                    plt_acc = True
                plt_res[method]["Accuracy"].append(loss_["Accuracy"])
    return plt_res, plt_acc


def print_loss_results_from_simulation(loss_results: dict):
    """
    Print the loss results from the simulation.
    Compatible with the nested loss_dict format:
    scenario -> value -> method -> test -> res_type -> metric_value

    Args:
        loss_results (dict): Nested results keyed
            scenario -> value -> method -> test -> {metric_name: metric_value}.
    """
    for scenario_key, values_dict in loss_results.items():
        print("#" * 10 + f" {scenario_key.upper()} TEST RESULTS " + "#" * 10)

        for scenario_value, methods_dict in values_dict.items():
            if scenario_key.lower() == "snr":
                print(f"{scenario_key} = {scenario_value} [dB]:")
            else:
                print(f"{scenario_key} = {scenario_value}:")

            for method, tests_dict in methods_dict.items():
                print(f"\t{method.upper(): <30}:")
                for test, metrics_dict in tests_dict.items():
                    txt = f"\t  {test: <20}: "
                    for metric_name, metric_value in metrics_dict.items():
                        if metric_value is not None:
                            if metric_name.lower() == "accuracy":
                                txt += f"{metric_name}: {metric_value * 100:.2f} % | "
                            else:
                                txt += f"{metric_name}: {metric_value:.6e} | "
                    print(txt)
                print("")
        print("\n")


Number = Union[int, float]


def resolve_param(value: Union[Number, Tuple[Number, Number]]) -> Number:
    """Resolves a parameter that may be a fixed value or a (low, high) range.

    Args:
        value (Number | tuple[Number, Number]): A scalar, or a (low, high) pair
            from which a random value is drawn (randint if both ints, else uniform).

    Returns:
        Number: The scalar itself, or a random sample from the given range.
    """
    if isinstance(value, (tuple, list)):
        low, high = value
        if isinstance(low, int) and isinstance(high, int):
            return random.randint(low, high)
        else:
            return random.uniform(low, high)
    return value


def validate_constant_sources_number(sources_num):
    """Asserts that every sample in a batch has the same number of sources.

    Args:
        sources_num (array-like): Per-sample source counts, shape [BS].

    Raises:
        Exception: If the source count is not identical across the batch.
    """
    if (sources_num != sources_num[0]).any():
        # in this case, the sources number is not the same for all samples in the batch
        raise Exception(f"train_model:"
                        f" The sources number is not the same for all samples in the batch.")


class SpectralNormalization(nn.Module):
    """
    Scale each matrix K in a batch by its largest singular value.

    Parameters
    ----------
    eps : float, optional (default=1e-12)
        Positive constant added to the denominator to avoid division by zero.
        It is saved as a buffer so it moves with the module across devices.
    """

    def __init__(self, eps: float = 1e-12):
        """Initializes the spectral-normalization module.

        Args:
            eps (float): Positive constant added to the denominator to avoid
                division by zero; registered as a buffer. Defaults to 1e-12.
        """
        super().__init__()
        # saved+loaded, moved with .to(), no grad, not in parameters()
        self.register_buffer("eps", torch.tensor(float(eps)))

    def forward(self, K: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        K : torch.Tensor
            Input batch, shape (B, M, N), ``float`` or ``complex`` dtype.

        Returns
        -------
        torch.Tensor
            Normalised batch, same shape, dtype, and device as K.
        """
        if K.ndim != 3:
            raise ValueError(
                f"SpectralNormalizeK expects (B,M,N) input, got {K.shape}"
            )

        if not torch.isfinite(K).all():
            # Replace NaN/Inf to avoid SVD failures in spectral norm
            K = torch.where(torch.isfinite(K), K, torch.zeros_like(K))
        sigma_max = torch.linalg.norm(K, ord=2, dim=(-2, -1))  # (B,)
        sigma_max = sigma_max.clamp_min(self.eps)  # avoid div‑0 when K ≈ 0
        K_hat = K / sigma_max[..., None, None]
        return K_hat


# ─────────────────── helper: build Φ (|S|×|U|) ──────────────────
def build_phi(array) -> Tensor:
    """Builds the binary selection matrix Phi mapping a virtual ULA onto sparse array positions.

    Each row corresponds to a physical sensor position in `array` and has a single
    1 in the column of the matching virtual-ULA index (positions 0..max(array)).

    Args:
        array (array-like): Integer sensor positions of the sparse array, length |S|.

    Returns:
        Tensor: Selection matrix Phi, shape [|S|, |U|] where |U| = max(array)+1,
            with 1.0 entries marking occupied positions.
    """
    # ---- One row per PHYSICAL sensor, one column per VIRTUAL ULA position ----
    # Phi is how a sparse geometry is expressed as a filled ULA with holes: it selects the |S|
    # positions that actually have a sensor out of the |U| the virtual array would have. Every
    # sparse-array routine here (co-array lifting, the CRB, the ADMM data-fit term) is built on it.
    max_element = array.max()
    s = torch.as_tensor(array, dtype=torch.int64, device=device)
    v = torch.arange(max_element + 1, dtype=torch.int64, device=device)   # The presumed ULA
    phi = torch.zeros(s.numel(), v.numel(), device=device)
    for i, p in enumerate(s):
        phi[i, (v == p).nonzero(as_tuple=True)[0]] = 1.0
    return phi


# ───────────── projections & prox  ─────────────

def hermitian_proj(X: Tensor) -> Tensor:
    """Projects a matrix onto the Hermitian set via 0.5*(X + X^H).

    Args:
        X (Tensor): Complex matrix, shape [..., N, N].

    Returns:
        Tensor: Hermitian matrix 0.5*(X + X^H), same shape as X.
    """
    # Nearest Hermitian matrix in Frobenius norm. A covariance MUST satisfy R = R^H; numerical
    # drift and the ADMM updates both break that, so this restores it exactly.
    return 0.5 * (X + X.conj().transpose(-2, -1))


def toeplitz_proj(H: Tensor) -> Tensor:
    """Projects each matrix onto the Toeplitz set by averaging along every diagonal.

    Args:
        H (Tensor): Batched square matrices, shape [B, L, L].

    Returns:
        Tensor: Toeplitz matrices, shape [B, L, L], where each diagonal is
            replaced by its mean value.
    """
    # ---- Average along every diagonal ----
    # A ULA covariance depends only on sensor SEPARATION, not absolute position, so it is constant
    # along each diagonal. Averaging is the nearest Toeplitz matrix in Frobenius norm -- and in the
    # sparse-array setting it is also the step that FILLS THE HOLES: a diagonal containing even one
    # measured lag propagates that value to every unmeasured entry on the same diagonal.
    B, L, _ = H.shape
    T = H.clone()
    for d in range(-L + 1, L):
        diag = H.diagonal(d, dim1=-2, dim2=-1)  # (B, L-|d|)
        mean = diag.mean(dim=-1, keepdim=True)
        T.diagonal(d, dim1=-2, dim2=-1).copy_(mean.expand_as(diag))
    return T


def psd_proj(T: Tensor) -> Tensor:
    """Projects a Hermitian matrix onto the PSD cone by clipping negative eigenvalues to zero.

    Eigenvectors are phase-normalized (first entry made real) before reconstruction.

    Args:
        T (Tensor): Batched Hermitian matrices, shape [B, N, N].

    Returns:
        Tensor: Nearest PSD matrices (in Frobenius norm), shape [B, N, N].
    """
    # ---- Clip negative eigenvalues to zero ----
    # The nearest PSD matrix in Frobenius norm. Needed because a covariance cannot have negative
    # eigenvalues, yet the preceding Toeplitz averaging can easily produce them.
    # The phase normalization makes the eigenvectors deterministic: eigh fixes an eigenvector only
    # up to a unit-modulus scalar, so without it the reconstruction is unstable run to run.
    lam, U = torch.linalg.eigh(T)
    phase = U[..., 0, :].angle()
    U = U * torch.exp(-1j * phase)[..., None, :]
    lam_clipped = torch.clamp(lam, min=0.0)
    return (U * lam_clipped.unsqueeze(-2)) @ U.transpose(-2, -1).conj()


def svt(Z: Tensor, tau) -> Tensor:
    """Applies the Singular Value Thresholding (SVT) proximal operator for the nuclear norm.

    Computes the SVD and soft-thresholds the singular values by `tau`
    (clamped at zero), i.e. prox of tau*||.||_nuclear.

    Args:
        Z (Tensor): Batched matrices, shape [B, M, N].
        tau (float | Tensor): Soft-threshold applied to singular values.

    Returns:
        Tensor: Thresholded (low-rank-shrunk) matrices, shape [B, M, N].
    """
    # ---- Soft-threshold the singular values ----
    # The proximal operator of the nuclear norm, and the low-rank half of the ADMM split. Shrinking
    # (rather than truncating) is what makes it the prox of a CONVEX surrogate for rank: small
    # singular values are driven exactly to zero, so rank drops without ever fixing it in advance.
    U, s, Vh = torch.linalg.svd(Z)
    s_shrink = torch.clamp(s - tau, min=0.0)
    return (U * s_shrink.unsqueeze(-2)) @ Vh

def diag_loading(mat: Tensor, training=False) -> Tensor:
    """Hermitian-symmetrizes a matrix and applies diagonal loading for numerical stability.

    Adds eps*I to the diagonal, plus a tiny Hermitian random dither during training.

    Args:
        mat (Tensor): Batched matrices, shape [B, N, N].
        training (bool): If True, adds a small Hermitian random perturbation.
            Defaults to False.

    Returns:
        Tensor: Loaded Hermitian matrices, shape [B, N, N].
    """
    # ---- Symmetrize, then load the diagonal ----
    # eigh on a nearly-singular matrix produces eigenvectors whose GRADIENTS blow up as two
    # eigenvalues approach each other, which is fatal when the decomposition sits inside a training
    # graph. The eps*I separates them; the training-only dither breaks exact degeneracies that a
    # constant load cannot.
    mat = hermitian_proj(mat)
    B, N, _ = mat.shape
    I = torch.eye(N, device=mat.device, dtype=mat.dtype).expand(B, N, N)

    eps = 1e-6   # loading
    sigma = 1e-6 if training else 0.0  # tiny training-only dither
    E = hermitian_proj(torch.randn_like(mat))
    return mat + eps*I + sigma*E

if __name__ == "__main__":
    # sum_of_diag example
    matrix = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]])
    sum_of_diag(matrix)

    matrix = torch.tensor([[1, 2, 3], [4, 5, 6], [7, 8, 9]])
    sum_of_diags_torch(matrix)

    # find_roots example
    coefficients = [1, -5, 6]
    find_roots(coefficients)

    # get_k_angles example
    grid_size = 6
    k = 3
    prediction = torch.tensor([0.1, 0.3, 0.5, 0.2, 0.4, 0.6])
    get_k_angles(grid_size, k, prediction)

    # get_k_peaks example
    grid_size = 6
    k = 3
    prediction = torch.tensor([0.1, 0.3, 0.5, 0.2, 0.4, 0.6])
    get_k_peaks(grid_size, k, prediction)

def estimate_snr_db(x, sources_num=None, eps=1e-12, cap_db=30.0):
    """Per-source, PER-ELEMENT SNR in dB, estimated from the sample covariance eigenvalues. [B] tensor.

    Per element is the scale the project's SNR labels use (Hof cArray, deck/doa_scenes.SNR_REF_ELEMENT).
    A source's eigenvalue holds its power summed over the array, ||a||^2 P, so it is divided by N:
    that is the AVERAGE element, within -0.7..+1.6 dB of the labels' reference element on the ULA3.

    Deployment-honest: uses only the snapshots, never the true noise power. The noise floor is the
    MEAN of the (N - M) smallest eigenvalues rather than the smallest one -- at T = 8 snapshots on
    a 5-element array the smallest eigenvalue is biased low by 81%, the tail mean by 14%.

    CAPPED AT cap_db. Validated against the SNR labels (deck/snr_estimator_check.py), bias = median of
    estimate - label:

        label band   our generator         real DataSim (4000 instances)
                     bias     std          bias     std
        5-10 dB     +0.70    1.98         +2.03    1.39
        10-20 dB    +0.58    1.89         +1.78    1.45
        20-30 dB    +0.52    1.90         +0.70    2.38
        30-45 dB    +0.43    1.98         -6.51    5.81
        45-90 dB      --                 -22.40    9.08

    Up to 30 dB it reads the label within ~2 dB. Above 30 dB the REAL recordings saturate, and that is
    a property of the data: a GT-projection measurement saturates the same way. Some impairment fills
    the noise subspace this averages over -- multipath is the likely one; 1 deg phase noise alone
    saturates much later -- so at high SNR it measures signal-to-impairment. Capping stops a saturated
    reading from being presented to a model as a confident high-SNR value. Where a true SNR is
    recorded, as in the DataSim database, use that instead of this.

    The first version of this table (+1.7..+2.0 dB below 30 dB) came from an ABSOLUTE eps = 1e-12 noise
    floor on whole-array power. On the physical-level recordings that floor read 6-7 dB low, which
    happened to cancel the missing division by N -- and so hid that our generator labelled
    whole-array SNR while DataSim labels per element.

    Args:
        x: snapshots [B, N, T] (complex); sources_num: M, defaults to 1 when unknown.
    Returns:
        [B] float64 tensor of estimated per-source SNR in dB.
    """
    import torch as _t
    X = x if _t.is_tensor(x) else _t.as_tensor(x)
    X = X.to(_t.complex128)
    if X.dim() == 2:
        X = X.unsqueeze(0)
    B, N, T = X.shape
    R = _t.einsum("bnt,bmt->bnm", X, X.conj()) / T
    w = _t.linalg.eigvalsh(R).real                                   # ascending [B, N]
    # Scale-free BEFORE any clamp: eps is relative to the mean eigenvalue. As an ABSOLUTE floor it
    # bound on the real DataSim recordings, whose physical noise eigenvalues sit near 1e-13: it lifted
    # the noise floor ~5x and read every instance ~6-7 dB low.
    w = w / w.mean(dim=1, keepdim=True).clamp_min(_t.finfo(w.dtype).tiny)
    m = 1 if sources_num is None else int(sources_num)
    m = max(1, min(m, N - 1))                                        # keep a noise subspace
    noise = w[:, :N - m].mean(dim=1).clamp_min(eps)
    signal = (w[:, N - m:].mean(dim=1) - noise).clamp_min(eps)       # ||a||^2 P: power over the ARRAY
    return (10.0 * _t.log10(signal / (N * noise))).clamp_max(float(cap_db))   # per ELEMENT
