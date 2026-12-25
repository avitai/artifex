"""Geometric model configuration classes.

This module provides dataclass-based configuration for geometric models
(PointCloud, Mesh, Voxel, Graph), following the established pattern from
GAN, VAE, Diffusion, Flow, and Autoregressive configs.

Geometric models generate 3D structures like point clouds, meshes, voxels,
and graphs.
"""

import dataclasses
from typing import Literal

from substrax.validation import validate_non_negative_int, validate_positive_int

from .base_dataclass import BaseConfig
from .base_network import BaseNetworkConfig
from .extension_config import ProteinExtensionsConfig
from .validation import (
    validate_dropout_rate,
    validate_non_negative_float,
)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class PointCloudNetworkConfig(BaseNetworkConfig):
    """Configuration for point cloud network architecture.

    This configures the transformer-based network used in point cloud models.
    It extends BaseNetworkConfig to inherit hidden_dims, activation, etc.

    Attributes:
        embed_dim: Embedding dimension for point representations
        num_heads: Number of attention heads
        num_layers: Number of transformer layers
        use_positional_encoding: Whether to use learned positional embeddings
    """

    embed_dim: int = 256
    num_heads: int = 8
    num_layers: int = 6
    use_positional_encoding: bool = True

    def __post_init__(self) -> None:
        """Validate point cloud network configuration."""
        super(PointCloudNetworkConfig, self).__post_init__()

        object.__setattr__(self, "embed_dim", validate_positive_int(self.embed_dim, "embed_dim"))
        object.__setattr__(self, "num_heads", validate_positive_int(self.num_heads, "num_heads"))
        object.__setattr__(self, "num_layers", validate_positive_int(self.num_layers, "num_layers"))

        # Validate embed_dim is divisible by num_heads
        if self.embed_dim % self.num_heads != 0:
            raise ValueError(
                f"embed_dim ({self.embed_dim}) must be divisible by num_heads ({self.num_heads})"
            )


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class GeometricConfig(BaseConfig):
    """Base configuration for geometric models.

    This is the base class for all geometric model configurations.
    Geometric models generate 3D structures like point clouds, meshes,
    voxels, and graphs.

    Attributes:
        dropout_rate: Global dropout rate for regularization
    """

    model_type: Literal["geometric"] = dataclasses.field(default="geometric", init=False)

    dropout_rate: float = 0.0

    def __post_init__(self) -> None:
        """Validate geometric configuration."""
        super(GeometricConfig, self).__post_init__()
        validate_dropout_rate(self.dropout_rate)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class PointCloudConfig(GeometricConfig):
    """Configuration for point cloud models.

    Point cloud models generate sets of 3D points, typically using
    transformer-based architectures with attention mechanisms.

    Attributes:
        network: Configuration for the point cloud network architecture
        num_points: Number of points in each point cloud
        point_dim: Dimensionality of each point (typically 3 for XYZ)
        use_normals: Whether to include point normals
        global_features_dim: Dimension of global feature vector
    """

    model_type: Literal["point_cloud"] = dataclasses.field(default="point_cloud", init=False)

    network: PointCloudNetworkConfig

    # Point cloud-specific fields
    num_points: int = 1024
    point_dim: int = 3
    use_normals: bool = False
    global_features_dim: int = 1024

    def __post_init__(self) -> None:
        """Validate PointCloud configuration."""
        super(PointCloudConfig, self).__post_init__()

        # Validate network type
        if not isinstance(self.network, PointCloudNetworkConfig):
            raise TypeError(
                f"network must be PointCloudNetworkConfig, got {type(self.network).__name__}"
            )

        object.__setattr__(self, "num_points", validate_positive_int(self.num_points, "num_points"))
        object.__setattr__(self, "point_dim", validate_positive_int(self.point_dim, "point_dim"))
        object.__setattr__(
            self,
            "global_features_dim",
            validate_positive_int(self.global_features_dim, "global_features_dim"),
        )


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class MeshNetworkConfig(BaseNetworkConfig):
    """Configuration for mesh network architecture.

    Attributes:
        embed_dim: Embedding dimension for vertex/face representations
        num_heads: Number of attention heads
        num_layers: Number of mesh processing layers
        edge_features_dim: Dimension of edge features
    """

    embed_dim: int = 256
    num_heads: int = 8
    num_layers: int = 4
    edge_features_dim: int = 64

    def __post_init__(self) -> None:
        """Validate mesh network configuration."""
        super(MeshNetworkConfig, self).__post_init__()

        object.__setattr__(self, "embed_dim", validate_positive_int(self.embed_dim, "embed_dim"))
        object.__setattr__(self, "num_heads", validate_positive_int(self.num_heads, "num_heads"))
        object.__setattr__(self, "num_layers", validate_positive_int(self.num_layers, "num_layers"))
        object.__setattr__(
            self,
            "edge_features_dim",
            validate_positive_int(self.edge_features_dim, "edge_features_dim"),
        )


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class MeshConfig(GeometricConfig):
    """Configuration for mesh models.

    Mesh models generate 3D meshes by deforming a subdivided unit icosphere template
    with ``10 * 4**subdivision_level + 2`` vertices and ``20 * 4**subdivision_level``
    triangular faces (matching ``pytorch3d.utils.ico_sphere`` and
    ``trimesh.creation.icosphere``).

    Attributes:
        network: Configuration for the mesh network architecture
        subdivision_level: Non-negative icosphere subdivision level (``0`` = 12 vertices,
            ``1`` = 42, ``2`` = 162, ``3`` = 642, ``4`` = 2562)
        vertex_dim: Dimensionality of each vertex (typically 3 for XYZ)
    """

    model_type: Literal["mesh"] = dataclasses.field(default="mesh", init=False)

    network: MeshNetworkConfig

    subdivision_level: int = 3
    vertex_dim: int = 3

    @property
    def num_vertices(self) -> int:
        """Number of vertices in the subdivided icosphere template."""
        return 10 * (4**self.subdivision_level) + 2

    def __post_init__(self) -> None:
        """Validate Mesh configuration."""
        super(MeshConfig, self).__post_init__()

        if not isinstance(self.network, MeshNetworkConfig):
            raise TypeError(f"network must be MeshNetworkConfig, got {type(self.network).__name__}")

        object.__setattr__(
            self,
            "subdivision_level",
            validate_non_negative_int(self.subdivision_level, "subdivision_level"),
        )
        object.__setattr__(self, "vertex_dim", validate_positive_int(self.vertex_dim, "vertex_dim"))


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class VoxelNetworkConfig(BaseNetworkConfig):
    """Configuration for voxel network architecture.

    Attributes:
        base_channels: Base number of channels in the 3D CNN
        num_layers: Number of 3D convolutional layers
        kernel_size: Size of 3D convolution kernels
        use_residual: Whether to use residual connections
    """

    base_channels: int = 64
    num_layers: int = 4
    kernel_size: int = 3
    use_residual: bool = True

    def __post_init__(self) -> None:
        """Validate voxel network configuration."""
        super(VoxelNetworkConfig, self).__post_init__()

        object.__setattr__(
            self, "base_channels", validate_positive_int(self.base_channels, "base_channels")
        )
        object.__setattr__(self, "num_layers", validate_positive_int(self.num_layers, "num_layers"))
        object.__setattr__(
            self, "kernel_size", validate_positive_int(self.kernel_size, "kernel_size")
        )


# Valid loss types for voxel models
VALID_VOXEL_LOSS_TYPES = ("bce", "dice", "focal", "mse")


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class VoxelConfig(GeometricConfig):
    """Configuration for voxel models.

    Voxel models generate 3D volumetric representations using 3D CNNs.

    Attributes:
        network: Configuration for the voxel network architecture
        voxel_size: Resolution of the voxel grid (voxel_size^3)
        voxel_dim: Number of channels per voxel (e.g., 1 for occupancy)
        use_sparse: Whether to use sparse voxel representation
        loss_type: Type of loss function ("bce", "mse", "focal")
        focal_gamma: Gamma parameter for focal loss (only used if loss_type="focal")
    """

    model_type: Literal["voxel"] = dataclasses.field(default="voxel", init=False)

    network: VoxelNetworkConfig

    voxel_size: int = 32
    voxel_dim: int = 1
    use_sparse: bool = False
    loss_type: str = "bce"
    focal_gamma: float = 2.0

    def __post_init__(self) -> None:
        """Validate Voxel configuration."""
        super(VoxelConfig, self).__post_init__()

        if not isinstance(self.network, VoxelNetworkConfig):
            raise TypeError(
                f"network must be VoxelNetworkConfig, got {type(self.network).__name__}"
            )

        object.__setattr__(self, "voxel_size", validate_positive_int(self.voxel_size, "voxel_size"))
        object.__setattr__(self, "voxel_dim", validate_positive_int(self.voxel_dim, "voxel_dim"))

        if self.loss_type not in VALID_VOXEL_LOSS_TYPES:
            raise ValueError(
                f"loss_type must be one of {VALID_VOXEL_LOSS_TYPES}, got '{self.loss_type}'"
            )


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class GraphNetworkConfig(BaseNetworkConfig):
    """Configuration for graph network architecture.

    Attributes:
        node_features_dim: Dimension of node features
        edge_features_dim: Dimension of edge features
        num_layers: Number of message passing layers
        num_mlp_layers: Number of MLP layers in each EGNN block
        aggregation: Type of aggregation ("mean", "sum", "max")
        use_attention: Whether to use attention for message passing
        norm_coordinates: Whether to normalize coordinates
        residual: Whether to use residual connections
    """

    node_features_dim: int = 64
    edge_features_dim: int = 32
    num_layers: int = 4
    num_mlp_layers: int = 2
    aggregation: str = "mean"
    use_attention: bool = True
    norm_coordinates: bool = True
    residual: bool = True

    def __post_init__(self) -> None:
        """Validate graph network configuration."""
        super(GraphNetworkConfig, self).__post_init__()

        object.__setattr__(
            self,
            "node_features_dim",
            validate_positive_int(self.node_features_dim, "node_features_dim"),
        )
        object.__setattr__(
            self,
            "edge_features_dim",
            validate_positive_int(self.edge_features_dim, "edge_features_dim"),
        )
        object.__setattr__(self, "num_layers", validate_positive_int(self.num_layers, "num_layers"))
        object.__setattr__(
            self, "num_mlp_layers", validate_positive_int(self.num_mlp_layers, "num_mlp_layers")
        )

        valid_aggregations = {"mean", "sum", "max"}
        if self.aggregation not in valid_aggregations:
            raise ValueError(
                f"aggregation must be one of {valid_aggregations}, got '{self.aggregation}'"
            )


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class GraphConfig(GeometricConfig):
    """Configuration for graph models.

    Graph models generate graph structures with nodes and edges,
    using message passing neural networks.

    Attributes:
        network: Configuration for the graph network architecture
        max_nodes: Maximum number of nodes in the graph
        max_edges: Maximum number of edges in the graph
        directed: Whether the graph is directed
    """

    model_type: Literal["graph"] = dataclasses.field(default="graph", init=False)

    network: GraphNetworkConfig

    max_nodes: int = 1024
    max_edges: int = 4096
    directed: bool = False

    def __post_init__(self) -> None:
        """Validate Graph configuration."""
        super(GraphConfig, self).__post_init__()

        if not isinstance(self.network, GraphNetworkConfig):
            raise TypeError(
                f"network must be GraphNetworkConfig, got {type(self.network).__name__}"
            )

        object.__setattr__(self, "max_nodes", validate_positive_int(self.max_nodes, "max_nodes"))
        object.__setattr__(self, "max_edges", validate_positive_int(self.max_edges, "max_edges"))


# ============================================================================
# Protein-specific geometric configurations
# ============================================================================


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class ProteinConstraintConfig:
    """Configuration for protein structural constraints.

    Attributes:
        backbone_weight: Weight for backbone bond length constraint
        bond_weight: Weight for general bond constraints
        angle_weight: Weight for bond angle constraints
        dihedral_weight: Weight for dihedral angle constraints
        phi_weight: Weight for phi angles (backbone dihedral)
        psi_weight: Weight for psi angles (backbone dihedral)
    """

    backbone_weight: float = 1.0
    bond_weight: float = 1.0
    angle_weight: float = 0.5
    dihedral_weight: float = 0.3
    phi_weight: float = 0.5
    psi_weight: float = 0.5

    def __post_init__(self) -> None:
        """Validate protein constraint weights."""
        validate_non_negative_float(self.backbone_weight, "backbone_weight")
        validate_non_negative_float(self.bond_weight, "bond_weight")
        validate_non_negative_float(self.angle_weight, "angle_weight")
        validate_non_negative_float(self.dihedral_weight, "dihedral_weight")
        validate_non_negative_float(self.phi_weight, "phi_weight")
        validate_non_negative_float(self.psi_weight, "psi_weight")


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class ProteinPointCloudConfig(PointCloudConfig):
    """Configuration for protein point cloud models.

    Extends PointCloudConfig with protein-specific parameters for
    modeling protein structures as point clouds of atoms.

    Attributes:
        num_residues: Number of amino acid residues
        num_atoms_per_residue: Atoms per residue (default 4 for backbone: N, CA, C, O)
        backbone_indices: Indices of backbone atoms in each residue
        extensions: Canonical protein extension bundle for this model
    """

    model_type: Literal["protein_point_cloud"] = dataclasses.field(
        default="protein_point_cloud", init=False
    )

    num_residues: int = 10
    num_atoms_per_residue: int = 4
    backbone_indices: tuple[int, ...] = (0, 1, 2, 3)
    extensions: ProteinExtensionsConfig | None = None

    def __post_init__(self) -> None:
        """Validate protein point cloud configuration."""
        super(ProteinPointCloudConfig, self).__post_init__()

        object.__setattr__(
            self, "num_residues", validate_positive_int(self.num_residues, "num_residues")
        )
        object.__setattr__(
            self,
            "num_atoms_per_residue",
            validate_positive_int(self.num_atoms_per_residue, "num_atoms_per_residue"),
        )

        # Validate backbone_indices
        if not self.backbone_indices:
            raise ValueError("backbone_indices cannot be empty")
        if max(self.backbone_indices) >= self.num_atoms_per_residue:
            raise ValueError(
                f"backbone_indices ({self.backbone_indices}) contains index >= "
                f"num_atoms_per_residue ({self.num_atoms_per_residue})"
            )
        if self.extensions is not None and not isinstance(self.extensions, ProteinExtensionsConfig):
            raise TypeError(
                f"extensions must be ProteinExtensionsConfig, got {type(self.extensions).__name__}"
            )

    @property
    def total_atoms(self) -> int:
        """Total number of atoms in the protein."""
        return self.num_residues * self.num_atoms_per_residue


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class ProteinGraphConfig(GraphConfig):
    """Configuration for protein graph models.

    Extends GraphConfig with protein-specific parameters for
    modeling protein structures as graphs with nodes (atoms/residues)
    and edges (bonds/contacts).

    Attributes:
        num_residues: Number of amino acid residues
        num_atoms_per_residue: Atoms per residue (default 4 for backbone)
        backbone_indices: Indices of backbone atoms in each residue
        extensions: Canonical protein extension bundle for this model
        node_dim: Dimension of node features (defaults to network.node_features_dim)
        edge_dim: Dimension of edge features (defaults to network.edge_features_dim)
    """

    model_type: Literal["protein_graph"] = dataclasses.field(default="protein_graph", init=False)

    num_residues: int = 10
    num_atoms_per_residue: int = 4
    backbone_indices: tuple[int, ...] = (0, 1, 2, 3)
    extensions: ProteinExtensionsConfig | None = None

    def __post_init__(self) -> None:
        """Validate protein graph configuration."""
        super(ProteinGraphConfig, self).__post_init__()

        object.__setattr__(
            self, "num_residues", validate_positive_int(self.num_residues, "num_residues")
        )
        object.__setattr__(
            self,
            "num_atoms_per_residue",
            validate_positive_int(self.num_atoms_per_residue, "num_atoms_per_residue"),
        )

        # Validate backbone_indices
        if not self.backbone_indices:
            raise ValueError("backbone_indices cannot be empty")
        if max(self.backbone_indices) >= self.num_atoms_per_residue:
            raise ValueError(
                f"backbone_indices ({self.backbone_indices}) contains index >= "
                f"num_atoms_per_residue ({self.num_atoms_per_residue})"
            )
        if self.extensions is not None and not isinstance(self.extensions, ProteinExtensionsConfig):
            raise TypeError(
                f"extensions must be ProteinExtensionsConfig, got {type(self.extensions).__name__}"
            )

    @property
    def total_atoms(self) -> int:
        """Total number of atoms in the protein."""
        return self.num_residues * self.num_atoms_per_residue

    @property
    def node_dim(self) -> int:
        """Node feature dimension from network config."""
        if self.network is not None:
            return self.network.node_features_dim
        return 64

    @property
    def edge_dim(self) -> int:
        """Edge feature dimension from network config."""
        if self.network is not None:
            return self.network.edge_features_dim
        return 32
