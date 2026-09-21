"""独立的 MVP 定点整数 DNA range codec 包。"""
from .quantization import quantize_frequencies, quantize_probabilities, TOTAL_FREQUENCY
from .probability import FrequencyTable, ProbabilityError, conditioned_table, quantize_probs
from .constraints import (
    ALPHABET, ConstraintConfig, ConstraintState, ConstraintError, DeadEndError,
    allowed_base_renormalization, renormalize_probabilities,
)
from .lm_adapter import LMProbabilityAdapter
from .baselines import MarkovModel, fixed_2bit_encode, fixed_2bit_decode, fixed_2bit_uniform, uniform_range_model, markov6_range_model, markov8_range_model
from .range_coder import RangeEncoder, RangeDecoder, RangeCodingError
from .frame import (
    Frame, FrameError, CRCError, MAGIC, FRAME_VERSION, VERSION, FLAG_ECC,
    HEADER_SIZE, CRC_SIZE, crc32_bytes, pack_frame, unpack_frame,
    build_frame, parse_frame, frame_to_nibbles, nibbles_to_bytes,
)
from .cifar import (
    CIFAR_DIR, BATCH_NAMES, TEST_BATCH, IMAGE_SIZE, IMAGE_BYTES,
    load_batch, load_image, rgb_to_gray, load_image_gray, verify_dataset,
)
from .fasta_manifest import (
    FASTA_SUFFIXES, FastaRecord, is_fasta_path, find_fasta_files,
    iter_fasta_records, split_records, build_manifest, write_manifest,
)
from .codec import RangeCodec, DNAEncoder, DNADecoder, CodecError, encode, decode
from .ecc import (
    PRIMITIVE_POLY, BLOCK_SIZE, MAX_PARITY, rs_generator, rs_encode, rs_decode,
    rs_split_encode, rs_split_decode,
)
from .dna_lm import (
    PAD, BOS, EOS, UNK, VOCAB_SIZE, BASE_TO_ID, ID_TO_BASE, encode_bases,
    decode_ids, DNA_LMConfig, DNA_LM, DNALMScorer, build_rope_cache,
)
from .dna_dataset import (
    WindowConfig, load_split_sequences, window_starts, DNAWindowDataset,
    make_window_dataset,
)
from .contig_store import (
    STORE_VERSION, IGNORE_INDEX, CODE_TABLE, CODE_TO_ID, build_contig_store,
    ContigStore, MemmapWindowDataset,
)
from .scoring import evaluate_model, sequence_next_base_stats
from .train_lm import TrainConfig, train_lm, resolve_device, lr_at
from .calibration import DinucleotideBias, fit_dinucleotide_bias
from .calibration2 import (
    CompositeCalibration, ALL_COMPONENTS, collect_model_probs, fit_composite_calibration,
)
from .softconstraint import (
    SoftConstraintConfig, adjust_probabilities, trailing_run, runlength_bias_from_stats,
    fit_soft_constraint, DeadEndError as SoftDeadEndError,
)
from .protocol2 import (
    P2_MAGIC, P2_VERSION, P2_HEADER_SIZE, source_size, StreamCodec, MVP2Codec,
    pack_stream_source, parse_stream_source, Codec2Error,
    encode_frame as encode_frame2, decode_frame as decode_frame2,
)
from .metrics import (
    gc_content, kmer_counts, kmer_frequencies, jsd, kmer_jsd,
    cpg_observed_expected, homopolymer_distribution, homopolymer_jsd,
    window_gc, window_cpg_oe, quantiles, bootstrap_ci, low_complexity_fraction,
    wasserstein, naturalness_report, naturalness_report2, psnr, ssim,
)
from .genome_manifest import (
    DEFAULT_VAL, DEFAULT_TEST, DEFAULT_EXCLUDE, iter_contig_records,
    assign_splits, build_manifest, write_manifest, load_manifest,
    manifest_contigs, stream_contig_sequence,
)
from .detector import (
    K_VALUES_DEFAULT, kmer_features, feature_matrix, DetectorConfig,
    grouped_split, bootstrap_auc_ci, classification_metrics,
    train_kmer_detector, train_mlp_detector, CharCNN, train_cnn_detector,
    one_hot_encode,
)
from .experiment import (
    ALL_MODELS, RANGE_MODELS, gray_to_tensor, encode_latent, decode_latent,
    build_frame_bytes, parse_frame_indices, ProbabilityModelFactory,
    make_constraints, encode_payload, decode_payload, body_ideal_bits,
    ImageResult, run_image, save_dna_fasta, read_dna_fasta,
)
from .protocol4 import (
    P4_MAGIC, P4_VERSION, P4_CODEC_ID, P4_DEFAULT_TOTAL, P4_FLAG_PARITY_MODELED,
    P4_GLOBAL, P4_GLOBAL_SIZE, P4_BLOCK_HEADER, P4_BLOCK_HEADER_SIZE,
    Codec4Error, P4Params, P4DecodeResult, BlockCodec4,
    bases_to_bytes as p4_bases_to_bytes, bytes_to_bases as p4_bytes_to_bases,
)
from .protocol4_batched import BatchedBlockCodec4

__all__ = [
    "TOTAL_FREQUENCY", "quantize_frequencies", "quantize_probabilities", "FrequencyTable", "ProbabilityError", "conditioned_table", "quantize_probs",
    "ALPHABET", "ConstraintConfig", "ConstraintState", "ConstraintError", "DeadEndError",
    "allowed_base_renormalization", "renormalize_probabilities", "LMProbabilityAdapter",
    "MarkovModel", "fixed_2bit_encode", "fixed_2bit_decode", "fixed_2bit_uniform", "uniform_range_model", "markov6_range_model", "markov8_range_model", "RangeEncoder", "RangeDecoder",
    "RangeCodingError", "Frame", "FrameError", "CRCError", "MAGIC", "FRAME_VERSION", "VERSION", "FLAG_ECC", "HEADER_SIZE", "CRC_SIZE", "crc32_bytes", "pack_frame", "unpack_frame", "build_frame", "parse_frame", "frame_to_nibbles", "nibbles_to_bytes",
    "CIFAR_DIR", "BATCH_NAMES", "TEST_BATCH", "IMAGE_SIZE", "IMAGE_BYTES", "load_batch", "load_image", "rgb_to_gray", "load_image_gray", "verify_dataset",
    "FASTA_SUFFIXES", "FastaRecord", "is_fasta_path", "find_fasta_files", "iter_fasta_records", "split_records", "build_manifest", "write_manifest", "DNAEncoder",
    "RangeCodec", "CodecError", "DNADecoder", "encode", "decode",
    "PRIMITIVE_POLY", "BLOCK_SIZE", "MAX_PARITY", "rs_generator", "rs_encode", "rs_decode", "rs_split_encode", "rs_split_decode",
    "PAD", "BOS", "EOS", "UNK", "VOCAB_SIZE", "BASE_TO_ID", "ID_TO_BASE", "encode_bases", "decode_ids", "DNA_LMConfig", "DNA_LM", "DNALMScorer", "build_rope_cache",
    "WindowConfig", "load_split_sequences", "window_starts", "DNAWindowDataset", "make_window_dataset",
    "evaluate_model", "sequence_next_base_stats", "TrainConfig", "train_lm", "resolve_device", "lr_at",
    "STORE_VERSION", "IGNORE_INDEX", "CODE_TABLE", "CODE_TO_ID", "build_contig_store", "ContigStore", "MemmapWindowDataset",
    "DinucleotideBias", "fit_dinucleotide_bias",
    "gc_content", "kmer_counts", "kmer_frequencies", "jsd", "kmer_jsd", "cpg_observed_expected", "homopolymer_distribution", "homopolymer_jsd", "window_gc", "low_complexity_fraction", "wasserstein", "naturalness_report", "psnr", "ssim",
    "DEFAULT_VAL", "DEFAULT_TEST", "DEFAULT_EXCLUDE", "iter_contig_records", "assign_splits", "build_manifest", "write_manifest", "load_manifest", "manifest_contigs", "stream_contig_sequence",
    "K_VALUES_DEFAULT", "kmer_features", "feature_matrix", "DetectorConfig", "grouped_split", "bootstrap_auc_ci", "classification_metrics", "train_kmer_detector", "train_mlp_detector", "CharCNN", "train_cnn_detector", "one_hot_encode",
    "ALL_MODELS", "RANGE_MODELS", "gray_to_tensor", "encode_latent", "decode_latent", "build_frame_bytes", "parse_frame_indices", "ProbabilityModelFactory", "make_constraints", "encode_payload", "decode_payload", "body_ideal_bits", "ImageResult", "run_image", "save_dna_fasta", "read_dna_fasta",
    "CompositeCalibration", "ALL_COMPONENTS", "collect_model_probs", "fit_composite_calibration",
    "SoftConstraintConfig", "adjust_probabilities", "trailing_run", "runlength_bias_from_stats", "fit_soft_constraint", "SoftDeadEndError",
    "P2_MAGIC", "P2_VERSION", "P2_HEADER_SIZE", "source_size", "StreamCodec", "MVP2Codec", "pack_stream_source", "parse_stream_source", "Codec2Error", "encode_frame2", "decode_frame2",
    "window_cpg_oe", "quantiles", "bootstrap_ci", "naturalness_report2",
    "P4_MAGIC", "P4_VERSION", "P4_CODEC_ID", "P4_DEFAULT_TOTAL", "P4_FLAG_PARITY_MODELED",
    "P4_GLOBAL", "P4_GLOBAL_SIZE", "P4_BLOCK_HEADER", "P4_BLOCK_HEADER_SIZE",
    "Codec4Error", "P4Params", "P4DecodeResult", "BlockCodec4", "BatchedBlockCodec4",
    "p4_bases_to_bytes", "p4_bytes_to_bases",
]
