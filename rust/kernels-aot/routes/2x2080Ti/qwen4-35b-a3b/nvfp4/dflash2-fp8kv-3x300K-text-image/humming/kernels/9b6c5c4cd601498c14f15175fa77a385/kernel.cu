
#include <humming/kernel/process_input.cuh>

struct ProcessInputActivation {
  static constexpr ActivationType kType = ActivationType::BinarySplit;

  CUDA_INLINE static float apply(float a, float b) {
    return (a / (1.f + expf(-a))) * b;
  }

};

class Config {
public:
  using SourceType = __half;
  using TargetType = FloatingPointType<32, 8, 23>;
  using GroupScaleType = Float32;
  using Activation = ProcessInputActivation;
  static constexpr auto kHiddenSize = 256u;
  static constexpr auto kQuantMode = InputQuantizationMode::Disabled;
  static constexpr auto kQuantGroupSize = 256u;
  static constexpr auto kUseMMajorInputScale = false;
  static constexpr auto kActivationType = ActivationType::BinarySplit;
  static constexpr auto kHadamardBlockSize = 1u;
  static constexpr auto kLayout = ProcessInputLayoutType::Normal;
  static constexpr auto kScatterWidth = 1u;
  static constexpr auto kZeroInvalid = false;
};

class TuningConfig {
public:
  static constexpr auto kThreadsPerTask = 32u;
  static constexpr auto kValuesPerThread = 8u;
  static constexpr auto kTokensPerBlock = 1u;
  static constexpr auto kUseTilePartition = true;
  static constexpr auto kSeparateOutputs = false;
  static constexpr auto kTwoStage = false;
  static constexpr auto kFinalizeTokensPerBlock = 4u;
  static constexpr auto kUsePdl = false;
};

using Context = ProcessInputContext<
    Config, TuningConfig, ProcessInputQuantizationPhase::Fused>;

extern "C" __constant__ uint32_t HIDDEN_SIZE = 256;
extern "C" __constant__ uint32_t QUANT_GROUP_SIZE = 256;
extern "C" __constant__ uint32_t USE_M_MAJOR_INPUT_SCALE = 0;
extern "C" __constant__ uint32_t HADAMARD_BLOCK_SIZE = 1;
extern "C" __constant__ uint32_t SCATTER_WIDTH = 1;
extern "C" __constant__ uint32_t ZERO_INVALID = 0;
extern "C" __constant__ uint32_t THREADS_PER_TASK = 32;
extern "C" __constant__ uint32_t VALUES_PER_THREAD = 8;
extern "C" __constant__ uint32_t TOKENS_PER_BLOCK = 1;
extern "C" __constant__ uint32_t USE_TILE_PARTITION = 1;
extern "C" __constant__ uint32_t SEPARATE_OUTPUTS = 0;
extern "C" __constant__ uint32_t TWO_STAGE = 0;
extern "C" __constant__ uint32_t FINALIZE_TOKENS_PER_BLOCK = 4;
extern "C" __constant__ uint32_t USE_PDL = 0;
extern "C" __constant__ uint32_t NUM_THREADS = Context::kThreads;
extern "C" __constant__ uint32_t INPUT_ROW_SIZE = Context::kInputRowSize;
extern "C" __constant__ uint32_t COLUMNS_PER_TASK = Context::kColumnsPerTask;
extern "C" __constant__ uint32_t OUTPUT_PACKING = Context::kOutputPacking;
extern "C" __constant__ uint32_t SOURCE_DTYPE_ID = FloatingPointType<16, 5, 10>::kId;
extern "C" __constant__ uint32_t TARGET_DTYPE_ID = Config::TargetType::kId;
extern "C" __constant__ uint32_t GROUP_SCALE_DTYPE_ID = FloatingPointType<32, 8, 23>::kId;
extern "C" __constant__ uint32_t LAYOUT = static_cast<uint32_t>(Config::kLayout);
extern "C" __constant__ uint32_t QUANT_MODE = static_cast<uint32_t>(Context::kQuantization);
extern "C" __constant__ uint32_t QUANTIZATION_PHASE = static_cast<uint32_t>(Context::kPhase);