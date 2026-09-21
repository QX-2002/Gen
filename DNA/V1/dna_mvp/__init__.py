"""独立的 MVP 包，可按需提供遗留源码模块。

VQ-VAE/image payload 模块直接位于本包内，因此从仓库根目录导入
``dna_mvp`` 无需安装即可工作。
"""
from pathlib import Path
_ROOT = Path(__file__).resolve().parent
# 保持既有 src 模块可导入，同时优先使用本包独立的
# VQ-VAE 与 payload 实现。
__path__ = [str(_ROOT), str(_ROOT.parent / "src" / "dna_mvp")]
from .vqvae import *
from .image_payload import *
from .quantization import *
from .probability import *
from .constraints import *
from .lm_adapter import *
from .baselines import *
from .range_coder import *
from .frame import *
from .cifar import *
from .fasta_manifest import *
from .codec import *
from .protocol2 import (P2_MAGIC, P2_VERSION, P2_HEADER_SIZE, source_size, StreamCodec,
                        BatchedStreamCodec, MVP2Codec, pack_stream_source, parse_stream_source,
                        Codec2Error, encode_frame as encode_frame2, decode_frame as decode_frame2)
from .ecc import *
from .dna_lm import *
from .dna_dataset import *
from .contig_store import *
from .scoring import *
from .train_lm import *
from .calibration import *
from .calibration2 import (CompositeCalibration, ALL_COMPONENTS, collect_model_probs,
                           fit_composite_calibration)
from .softconstraint import (SoftConstraintConfig, adjust_probabilities, trailing_run,
                             runlength_bias_from_stats, fit_soft_constraint)
from .metrics import *
from .genome_manifest import *
from .detector import *
from .experiment import *
from .protocol3 import (P3Params, BlockCodec3, P3DecodeResult, Codec3Error, BlockDecodeError)
from .cover import (CoverWindow, CoverManifest, build_cover_window, build_manifest,
                    gc_target_profile, cpg_target_profile, to_constraint, to_global_constraint,
                    load_contig_codes)
from .mvp5g_frame import (P5G_MAGIC as P5G_FRAME_MAGIC, P5G_VERSION as P5G_FRAME_VERSION,
                          P5G_CODEC_ID as P5G_FRAME_CODEC_ID, P5G_FLAG_LATENT_ENTROPY,
                          P5G_FLAG_ECC as P5G_FRAME_FLAG_ECC, P5GFrameError, P5GCRCError,
                          LatentHuffmanTable, empirical_entropy_bits, P5GFrame,
                          pack_p5g_frame, unpack_p5g_frame, frame_content_hash)
from .mvp5g_codec import (P5G_GLOBAL, P5G_GLOBAL_SIZE, P5G_BLOCK_HEADER,
                          P5G_BLOCK_HEADER_SIZE, P5G_PROB_FLOOR, P5G_PREAMBLE_ID,
                          P5G_DEFAULT_TOTAL, Codec5Error, BlockDecodeError as P5GBlockDecodeError,
                          P5GParams, P5GDecodeResult, BlockCodec5, BatchedBlockCodec5,
                          FixedBatchModel, bases_to_bytes as p5g_bases_to_bytes,
                          bytes_to_bases as p5g_bytes_to_bases)
from .mvp5g_calibrator import (P5GCalibration, P5GCalibratorConfig, build_calibrator,
                               fit_p5g_calibration, feedback_key, apply_feedback,
                               KINDS as P5G_CALIBRATOR_KINDS)
from .mvp5gp_models import (CandidateSpec as P5GCandidateSpec, CANDIDATES as P5G_CANDIDATES,
                            HFDNAAdapter, load_candidate as load_p5gp_candidate,
                            checkpoint_hash as p5gp_checkpoint_hash)
from .mvp5gp_eval import (lm_eval as p5gp_lm_eval, zero_shot_detector as p5gp_zero_shot_detector,
                          naturalness_panel as p5gp_naturalness_panel)

