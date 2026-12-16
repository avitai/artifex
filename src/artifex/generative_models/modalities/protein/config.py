"""Configuration helpers for the protein modality."""

from artifex.generative_models.core.configuration import (
    ProteinExtensionConfig,
    ProteinExtensionsConfig,
    ProteinMixinConfig,
)


def create_default_protein_config() -> ProteinExtensionsConfig:
    """Create the canonical default protein extension bundle.

    Returns:
        Typed default bundle for protein extensions.
    """
    return ProteinExtensionsConfig(
        name="default_protein_extensions",
        bond_length=ProteinExtensionConfig(
            name="bond_length",
            weight=1.0,
            bond_length_weight=1.0,
            ideal_bond_lengths={
                "N-CA": 1.45,
                "CA-C": 1.52,
                "C-N": 1.33,
            },
        ),
        bond_angle=ProteinExtensionConfig(
            name="bond_angle",
            weight=0.5,
            bond_angle_weight=0.5,
            ideal_bond_angles={
                "CA-C-N": 2.025,
                "C-N-CA": 2.11,
                "N-CA-C": 1.94,
            },
        ),
        backbone=ProteinExtensionConfig(
            name="backbone",
            weight=1.0,
            bond_length_weight=1.0,
            bond_angle_weight=0.5,
        ),
        mixin=ProteinMixinConfig(
            name="protein_mixin",
            weight=1.0,
            embedding_dim=16,
            num_aa_types=21,
        ),
    )
