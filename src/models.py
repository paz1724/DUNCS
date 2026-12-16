"""Subspace-Net 
Details
----------
Name: models.py
Authors: Dor Haim Shmuel, Arad Gast
Created: 01/10/21
Edited: 29/05/24
"""
import torch
import os
from pathlib import Path

# Imports
import warnings
# Internal Imports
from src.system_model import SystemModel
from src.models_pack.trans_music import TransMUSIC
from src.models_pack.subspacenet import SubspaceNet
from src.models_pack.dcd_music import DCDMUSIC
from src.models_pack.deep_augmented_music import DeepAugmentedMUSIC
from src.models_pack.deep_cnn import DeepCNN
from src.models_pack.deep_root_music import DeepRootMUSIC
from src.models_pack.sparse_net import SparseNet
from src.models_pack.sparse_cov_admm_unfold import DUNCS
from src.models_pack.du_mfocuss import DUMFOCUSS
from src.models_pack.doa_former import DoAFormer
from src.models_pack.doa_former_lite import DoAFormerLite
from src.models_pack.doa_swin import DoASwinNet
from src.models_pack.doa_caps import DoACaps
from src.models_pack.mfocuss import MFOCUSS
from src.models_pack.spice import SPICE
from src.config.simulation_config import SystemModelParams
from src.utils import device


# warnings.simplefilter("ignore")


class ModelGenerator(object):
    """
    Generates an instance of the desired model, according to model configuration parameters.
    Attributes:
            model_type(str): The network type
            system_model_params(SystemModelParams): the system model parameters.
            model_params(dict): The parameters for the model.
            model(nn.Module) : An instance of the model
    """

    def __init__(self):
        """
        Initialize ModelParams object.
        """
        self.model_type: str = str(None)
        self.system_model: SystemModel = None
        self.model_params: dict = None

    def set_model_type(self, model_type: str):
        """
        Set the model type.

        Parameters:
            model_type (str): The model type.

        Returns:
            ModelGenerator: The updated ModelGenerator object.

        Raises:
            ValueError: If model type is not provided.
        """
        if not isinstance(model_type, str):
            raise ValueError(
                "ModelGenerator.set_model_type: model type has not been provided"
            )
        self.model_type = model_type
        return self

    def set_system_model(self, system_model: SystemModel):
        """
        Set the system model.

        Parameters:
            system_model (SystemModel): The system model.

        Returns:
            ModelGenerator: The updated ModelParams object.

        Raises:
            ValueError: If system_model is not provided.
        """
        if not isinstance(system_model, SystemModel):
            raise ValueError(
                "ModelGenerator.set_system_model: system model params has not been provided"
            )
        self.system_model = system_model
        return self

    def set_model_params(self, model_params: dict):
        """
        Set the model params.

        Parameters:
            model_params (dict): The model's parameters.

        Returns:
            ModelGenerator: The updated ModelParams object.

        Raises:
            ValueError: If model type is not provided.
        """
        if not isinstance(model_params, dict):
            raise ValueError(
                "ModelGenerator.set_model_params: model params has not been provided"
            )
        # verify params for model.
        try:
            self.__verify_model_params(model_params)
        except Exception as e:
            print(e)
        self.model_params = model_params
        return self

    def set_model(self):
        """
        Set the model based on the model type and system model parameters.

        Parameters:
            system_model_params (SystemModelParams): The system model parameters.

        Returns:
            ModelParams: The updated ModelParams object.

        Raises:
            Exception: If the model type is not defined.
        """
        if self.model_type.startswith("DA-MUSIC"):
            self.__set_da_music()
        elif self.model_type.startswith("DR_MUSIC"):
            self.__set_dr_music()
        elif self.model_type.startswith("DeepCNN"):
            self.__set_deepcnn()
        elif self.model_type.startswith("SubspaceNet"):
            self.__set_subspacenet()
        elif self.model_type.startswith("DCDMUSIC"):
            self.__set_dcd_music()
        elif self.model_type.startswith("TransMUSIC"):
            self.__set_transmusic()
        elif self.model_type.startswith("SparseNet"):
            self.__set_sparse_net()
        elif self.model_type.startswith("DUNCS"):
            self.__set_duncs()
        elif self.model_type.startswith("DUMFOCUSS"):
            self.__set_du_mfocuss()
        elif self.model_type.startswith("MFOCUSS"):
            self.__set_mfocuss()
        elif self.model_type.startswith("SPICE"):
            self.__set_spice()
        elif self.model_type.startswith("DoASwin"):           # the Swin/Caps pilot (2026-12-15)
            self.model = DoASwinNet(system_model=self.system_model, **self.model_params)
        elif self.model_type.startswith("DoACaps"):
            self.model = DoACaps(system_model=self.system_model, **self.model_params)
        elif self.model_type.startswith("DoAFormerLite"):     # before "DoAFormer", which it also starts with
            self.__set_doa_former_lite()
        elif self.model_type.startswith("DoAFormer"):
            self.__set_doa_former()
        else:
            raise Exception(f"ModelGenerator.set_model: Model type {self.model_type} is not defined")

        return self

    def load_model(self, state_dict_path: str = None):
        """Loads saved weights into the generated model.

        Args:
            state_dict_path (str, optional): Path to the saved state dict. Defaults to
                the final_models path derived from the model file name.

        Returns:
            nn.Module: The model with loaded weights.
        """
        if state_dict_path is None:
            state_dict_path = self.paths["saving"] / "final_models" / self.model.get_model_file_name()

        state_dict = torch.load(state_dict_path, map_location=device)
        self.model.load_state_dict(state_dict)
        return self.model


    def __set_subspacenet(self):
        """Instantiates a SubspaceNet model from the current params into self.model."""
        self.model = SubspaceNet(system_model=self.system_model, **self.model_params)

    def __set_dcd_music(self):
        """Instantiates a DCDMUSIC model from the current params into self.model."""
        tau = self.model_params.get("tau")
        self.model = DCDMUSIC(tau=tau,
                              system_model=self.system_model)

    def __set_transmusic(self):
        """Instantiates a TransMUSIC model from the current params into self.model."""
        self.model = TransMUSIC(system_model=self.system_model)

    def __set_deepcnn(self):
        """Instantiates a DeepCNN model (using N and grid_size) into self.model."""
        N = self.system_model.params.N
        grid_size = self.model_params.get("grid_size")
        self.model = DeepCNN(N=N, grid_size=grid_size)

    def __set_da_music(self):
        """Instantiates a DeepAugmentedMUSIC model (using N, T, M) into self.model."""
        N = self.system_model.params.N
        T = self.system_model.params.T
        M = self.system_model.params.M
        self.model = DeepAugmentedMUSIC(N=N, T=T, M=M)

    def __set_dr_music(self):
        """Instantiates a DeepRootMUSIC model (using tau and activation_value) into self.model."""
        tau = self.model_params.get("tau")
        activation_val = self.model_params.get("activation_value")
        self.model = DeepRootMUSIC(tau=tau, activation_value=activation_val)

    def __set_sparse_net(self):
        """Instantiates a SparseNet model from the current params into self.model."""
        self.model = SparseNet(system_model=self.system_model, **self.model_params)

    def __set_duncs(self):
        """Instantiates a DUNCS model from the current params into self.model."""
        self.model = DUNCS(system_model=self.system_model, **self.model_params)

    def __set_du_mfocuss(self):
        """Instantiates a DU-MFOCUSS model from the current params into self.model."""
        self.model = DUMFOCUSS(system_model=self.system_model, **self.model_params)

    def __set_mfocuss(self):
        """Instantiates a classical MFOCUSS baseline from the current params into self.model."""
        self.model = MFOCUSS(system_model=self.system_model, **self.model_params)

    def __set_spice(self):
        """Instantiates a SPICE (covariance-matching) baseline from the current params into self.model."""
        self.model = SPICE(system_model=self.system_model, **self.model_params)

    def __set_doa_former(self):
        """Instantiates a DoAFormer model from the current params into self.model."""
        self.model = DoAFormer(system_model=self.system_model, **self.model_params)

    def __set_doa_former_lite(self):
        """Instantiates a DoAFormer-Lite model from the current params into self.model."""
        self.model = DoAFormerLite(system_model=self.system_model, **self.model_params)

    def __verify_model_params(self, model_params):
        """
        There are different models, and each one has different set of parameters to set.
        This function just verify the correctness of the params depending on the model.

        Args:
            model_params (dict): The model-specific parameters to validate.

        Raises:
            ValueError: If no verification is supported for the current model type.
        """

        if self.model_type.lower() == "subspacenet":
            self.__verify_subspacenet_params(model_params)
        elif self.model_type.lower() == "dcdmusic":
            self.__verify_dcdmuisc_params(model_params)
        elif self.model_type.lower() == "transmusic":
            self.__verify_transmusic_params(model_params)
        elif self.model_type.lower() in ("dumfocuss", "doaformer", "doaformerlite", "mfocuss", "doaswin", "doacaps"):
            pass  # No constraints on these models' params.
        else:
            raise ValueError(f"ModelGenerator.__verify_model_params:"
                             f" currently there is no verification support for {self.model_type}")

    def __verify_transmusic_params(self, model_params):
        """Verifies TransMUSIC model parameters (no-op; no constraints currently).

        Args:
            model_params (dict): The TransMUSIC model parameters.
        """
        pass

    def __verify_subspacenet_params(self, model_params):
        """Verifies SubspaceNet model parameters (tau, field_type, diff_method).

        Args:
            model_params (dict): Expects keys tau (int < T), field_type ("far"/"near"),
                and diff_method (valid for the chosen field type).

        Raises:
            ValueError: If any parameter is missing or invalid for the field type.
        """
        tau = model_params.get("tau")
        if not isinstance(tau, int) or not (tau < self.system_model.params.T):
            raise ValueError(f"ModelGenerator.__verify_subspacenet_params:"
                             f" Tau has to be an int and smaller than T")

        field_type = model_params.get("field_type")
        if not isinstance(field_type, str) or not (field_type.lower() in ["far", "near"]):
            raise ValueError(f"ModelGenerator.__verify_subspacenet_params:"
                             f"field_type has to be a str and the possible values are far or near.")

        diff_method = model_params.get("diff_method")
        if isinstance(diff_method, str):
            if field_type.lower() == "far":
                if not (diff_method.lower() in ["root_music", "esprit", "music_1d"]):
                    raise ValueError(f"ModelGenerator.__verify_subspacenet_params:"
                                     f"for Far field possible diff methods are: root_music, esprit or music_1d")
            else:  # field_type.lower() == "near":
                if not (diff_method.lower() in ["music_1d", "music_2d"]):
                    raise ValueError(f"ModelGenerator.__verify_subspacenet_params:"
                                     f"for Near field possible diff methods are: music_2d or music_1d")
        else:
            raise ValueError(f"ModelGenerator.__verify_subspacenet_params:"
                             f"field type was not given as a model param.")

    def __verify_dcdmuisc_params(self, model_params):
        """Verifies DCDMUSIC model parameters (tau).

        Args:
            model_params (dict): Expects key tau (int < T).

        Raises:
            ValueError: If tau is not an int or is not smaller than T.
        """
        tau = model_params.get("tau")
        if not isinstance(tau, int) or not (tau < self.system_model.params.T):
            raise ValueError(f"ModelGenerator.__verify_dcdmuisc_params:"
                             f" Tau has to be an int and smaller than T")


    def __str__(self):
        """Returns the generated model's name as a string."""
        return f"{self.model.get_model_name()}"



def get_model(model_name: str, params: dict, system_model: SystemModel):
    """Builds a model and loads its saved weights from disk.

    Args:
        model_name (str): The model type key (e.g. "DUNCS", "SparseNet").
        params (dict): The model-specific parameters.
        system_model (SystemModel): Array geometry and signal parameters.

    Returns:
        nn.Module: The instantiated model on device, with weights loaded if found.
    """
    model_config = (
        ModelGenerator()
        .set_model_type(model_name)
        .set_system_model(system_model)
        .set_model_params(params)
        .set_model()
    )
    model = model_config.model
    path = os.path.join(Path(__file__).parent.parent, "data", "weights", "final_models", model.get_model_file_name())
    try:
        model.load_state_dict(torch.load(path))
    except FileNotFoundError as e:
        print("####################################")
        print(e)
        print("####################################")
        try:
            print(f"Model {model_name} not found in final_models, trying to load from temp weights.")
            path = os.path.join(Path(__file__).parent.parent, "data", "weights", model.get_model_file_name())
            model.load_state_dict(torch.load(path))
        except FileNotFoundError as e:
            print("####################################")
            print(e)
            print("####################################")
            warnings.warn(f"get_model: Model {model_name} not found")
    return model.to(device)