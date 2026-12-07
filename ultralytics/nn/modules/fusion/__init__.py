"""Fusion modules package aggregating fusion-related blocks.
This subpackage hosts fusion modules for multimodal/RGBT feature interaction,
including CFFormer-style FCM/FFN blocks, ICAFusion variants, CTF, and
DEYOLO's DEA/BiFocus family (DEA, DECA, DEPA, BiFocus, C2f_BiFocus).
"""

# Export only the public fusion blocks needed by outer code
from .FCM_FFN import (
    FeatureFusion,
    FeatureInteraction,
    ChannelEmbed,
    CrossAttention,
    FCM,
    FCMFeatureFusion,  # 二创：FCM→FFM 串联封装
    ConvFFN_GLU,       # 二创：卷积版 FFN（GLU 门控）
)
from .CAM import CAM  # Cross-Modal Attention Mechanism

# 拆分后的独立模块文件导入（保持对外类名不变）
from .ssa import SequenceShuffleAttention
from .fcm_comp import FeatureComplementaryMapping
from .tsa import TokenSelectiveAttention
from .sefn import SEFN
from .edffn import EDFFN
from .msaa import FusionConvMSAA
from .iia import IIA
from .hfp import HighFrequencyPerception
from .sdfm import SpatialDependencyPerception
from .msc import MSC
from .pst import PST
from .icafusion import NiNfusion  # public
from .ctf import CrossTransformerFusion, MultiHeadCrossAttention  # public
from .deyolo import DEA, DECA, DEPA, BiFocus, C2f_BiFocus  # public
# RD 模块导出（YOLO-RD 核心模块）
from .RD import DConv, RepNCSPELAND  # public (YOLO-RD core modules)
from .UniRGB_IR import (
    SpatialPriorModuleLite,
    ConvMixFusion,
    ScalarGate,
    ChannelGate,
    ncc,
)  # public
# MROD-YOLO 模块（早期融合）
from .mrod import GCB, MJRNet
# UMIS-YOLO 模块（频域增强融合 + 残差特征融合）
from .dyt import DyT
from .fdfef import FDFEF
from .rff import RFF
# 跨模态融合模块（CIDAF/CGAFusion/DAF/WDAF）
from .cidaf import CIDAF
from .cgafusion import CGAFusion
from .daf import DAF, DynamicAlignFusion
from .wdaf import WDAF
from .egcwaf import EGCWAF, EGCWAF_Lite, EGCWAF_GDFF, EGCWAF_BCR, EGCWAF_WOCF, EGCWAF_CAMoE
from .qcmrf import QCMRF
from .edge_aux import EdgeAuxFusion
from .bief import BIEF
from .edcf import EDCF
from .lrcf import LRCF
from .dpcf import DPCF
from .mcspfusion import MCSPFusion
from .etcfusion import ETCFusion
from .setcfusion import SETCFusion
from .edge_dominant import EdgeAnchoredRGBFusion, EdgeDominantCSPFusion, DCCRFusion, ERCFusion
from .frefusion import FreFusion, DBFreFusion, MFDFFusion, RGFreFusion
from .glsa_mcif import EdgeResidualCalibratedConcat, EdgeGuidedMCIFConcat, GLSAMCIFConcat, RGBEdgeGLSAMCIFFusion
from .cserfusion import CSERFusionP4, CSERFusionP5
from .sbrfusion import SBRFusion
from .betfusion import BETFusion
from .arecfusion import ARECFusion
from .pcsef import PCSEFusion
from .cgbdfusion import CGBDFusion
from .aicefusion import AICEFusion
from .ecssfusion import ECSSFusion
from .brtfusion import BRTFusion
from .pccfusion import PCCFusion
from .liafusion import LIAFusion
from .sabf import SABFEncoder
from .cotafusion import COTAFusion
from .cpcrfusion import CPCRFusion
from .sccrfusion import SCCRFusion
from .cbstfusion import CBSTFusion, CBSTFusionV2
from .mpcfusion import MPCFusion
from .idmfusion import IDMFusion
from .hcrfusion import HCRFusion
from .sprfusion import SPRFusion
from .dsefusion import DSEFusion, DSEGeometry, FGDSEFusion
from .ebcr import EBCR
from .bcv import BCV
from .modality_ablation import ModalityAblationConcat

__all__ = (
    'FeatureFusion', 'FeatureInteraction', 'ChannelEmbed', 'CrossAttention', 'FCM', 'FCMFeatureFusion', 'CAM',
    # Advanced fusion/attention blocks
    'SequenceShuffleAttention', 'FeatureComplementaryMapping', 'TokenSelectiveAttention', 'SEFN', 'EDFFN',
    'FusionConvMSAA', 'IIA', 'HighFrequencyPerception', 'SpatialDependencyPerception', 'MSC', 'PST',
    'ConvFFN_GLU', 'NiNfusion', 'CrossTransformerFusion', 'MultiHeadCrossAttention',
    'DEA', 'DECA', 'DEPA', 'BiFocus', 'C2f_BiFocus',
    'DConv', 'RepNCSPELAND',  # RD 模块
    'SpatialPriorModuleLite', 'ConvMixFusion', 'ScalarGate', 'ChannelGate', 'ncc',
    # MROD-YOLO 模块（早期融合）
    'GCB', 'MJRNet',
    # UMIS-YOLO 模块（频域增强融合 + 残差特征融合）
    'DyT', 'FDFEF', 'RFF',
    # 跨模态融合模块
    'CIDAF', 'CGAFusion', 'DAF', 'DynamicAlignFusion', 'WDAF',
    'EGCWAF', 'EGCWAF_Lite', 'EGCWAF_GDFF', 'EGCWAF_BCR', 'EGCWAF_WOCF', 'EGCWAF_CAMoE',
    'QCMRF', 'EdgeAuxFusion', 'BIEF', 'EDCF', 'LRCF', 'DPCF', 'MCSPFusion',
    'ETCFusion', 'SETCFusion', 'EdgeAnchoredRGBFusion', 'EdgeDominantCSPFusion', 'DCCRFusion', 'ERCFusion',
    'FreFusion', 'DBFreFusion', 'MFDFFusion', 'RGFreFusion',
    'EdgeResidualCalibratedConcat', 'EdgeGuidedMCIFConcat', 'GLSAMCIFConcat', 'RGBEdgeGLSAMCIFFusion',
    'SBRFusion', 'BETFusion', 'ARECFusion', 'PCSEFusion', 'CGBDFusion', 'AICEFusion', 'ECSSFusion', 'BRTFusion',
    'PCCFusion',
    'LIAFusion',
    'SABFEncoder',
    'COTAFusion',
    'CPCRFusion',
    'SCCRFusion',
    'CBSTFusion',
    'CBSTFusionV2',
    'MPCFusion',
    'IDMFusion',
    'HCRFusion',
    'SPRFusion',
    'DSEFusion',
    'DSEGeometry',
    'FGDSEFusion',
    'EBCR',
    'BCV',
    'ModalityAblationConcat',
    'CSERFusionP4', 'CSERFusionP5',

)
