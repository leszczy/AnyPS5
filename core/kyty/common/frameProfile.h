#ifndef KYTY_COMMON_FRAME_PROFILE_H_
#define KYTY_COMMON_FRAME_PROFILE_H_

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>

namespace Common::FrameProfile {

enum class Stage : uint8_t {
	Other,
	Idle,
	Callback,
	Urgent,
	Dispatch,
	Draw,
	PipelineLookup,
	CompileWait,
	PrepareBindings,
	Tables,
	BindImages,
	BindBuffers,
	ImageHeap,
	Commit,
	DescriptorWrites,
	ResetBindings,
	Barriers,
	Flush,
	Submit,
	Replay,
	Mirror,
	Parse,
	Resolve,
	WaitGpu,
	WaitOps,
	WaitCopies,
	WaitMirror,
	QueueLock,
	VkSubmit,
	WaitLabel,
	WaitFlip,
	Readback,
	Label,
	Flip,
	Sync,
	Query,
	Eop,
	Writeback,
	Fault,
	Unmap,
	Evict,
	Upload,
	Stream,
	GuestFlush,
	Count
};

enum class Counter : uint8_t {
	Dispatches,
	Draws,
	DescriptorsWritten,
	TableSlotsResolved,
	PipelinesMissed,
	Waits,
	Submits,
	Callbacks,
	Barriers,
	GenericServed,
	Skipped,
	Fallbacks,
	NullImages,
	Compiles,
	CompileUs,
	CompileWords,
	GuestSubmits,
	GuestFlips,
	GuestFlipWaitUs,
	MirrorBoundKib,
	MirrorUnboundKib,
	LabelGpuGraphics,
	LabelGpuCompute,
	LabelGpuWrite,
	LabelGpuDma,
	LabelSubmitRelease,
	LabelSubmitWrite,
	LabelSubmitPending,
	LabelSubmitCompare,
	LabelSubmitHost,
	LabelSubmitCpuDependency,
	LabelSubmitCpuWrite,
	LabelDeferredWrite,
	LabelDecision,
	CpWaitInstr,
	CpWaitKnownTrue,
	CpWaitKnownFalse,
	CpWaitKnownSameQueue,
	CpWaitKnownOtherQueue,
	CpWaitUnknownValue,
	CpWaitShaderBytes,
	CpWaitNoWriter,
	CpDecisionInstr,
	CpDecisionKnown,
	CpSuspendUs,
	CpSuspendWaitRegMem,
	CpSuspendMemSemaphore,
	CpSuspendRewind,
	CpSuspendIndirectRegister,
	CpSuspendIndirectBuffer,
	CpSuspendConditional,
	CpSuspendPredication,
	CpSuspendWrite,
	CpSuspendOther,
	CpSuspendLt100Us,
	CpSuspendLt250Us,
	CpSuspendLt500Us,
	CpSuspendLt1Ms,
	CpSuspendLt2Ms,
	CpSuspendLt4Ms,
	CpSuspendLt8Ms,
	CpSuspendGe8Ms,
	CpWaitPoint,
	CpWaitHostReady,
	CpWaitExecution,
	CpWaitReleaseMem,
	CpWaitWriteData,
	CpWaitDmaData,
	CpWaitFallback,
	GuestSuspendPointUs,
	GuestFrameReadyUs,
	LabelsReleased,
	LabelsReleasedData,
	LabelsReleasedClock,
	HostImportQueries,
	HostImportRequestedBytes,
	HostImportFallbacks,
	HostImportFallbackBytes,
	Count
};

enum class Gauge : uint8_t { VramUsageMib, VramBudgetMib, MirrorResidentMib, Pipelines, Count };

enum class EventKind : uint8_t { Stall, Skip, Fallback, NullImage, Count };

enum class OpKind : uint8_t { None, Draw, Dispatch, Callback, Count };

enum class ThreadKind : uint8_t { Other, Guest, Execute, Resolve, Record, SubmitAhead, Mirror, Compile, Count };

enum class GpuOp : uint8_t { Begin, End, Dispatch, Draw, Copy, Barrier, Pass, Other, Count };

inline constexpr size_t   StageCount   = static_cast<size_t>(Stage::Count);
inline constexpr size_t   CounterCount = static_cast<size_t>(Counter::Count);
inline constexpr size_t   GaugeCount   = static_cast<size_t>(Gauge::Count);
inline constexpr size_t   KindCount    = static_cast<size_t>(ThreadKind::Count);
inline constexpr size_t   GpuOpCount   = static_cast<size_t>(GpuOp::Count);
inline constexpr uint16_t NoNode       = 0xffffu;

[[nodiscard]] std::string_view StageName(Stage stage);
[[nodiscard]] std::string_view CounterName(Counter counter);
[[nodiscard]] std::string_view KindName(ThreadKind kind);
[[nodiscard]] std::string_view GpuOpName(GpuOp op);
[[nodiscard]] ThreadKind       KindOfThreadName(std::string_view name);
[[nodiscard]] bool             IsWait(Stage stage);
[[nodiscard]] bool             IsContext(Stage stage);

namespace Detail {
extern std::atomic<bool> g_on;
extern std::atomic<bool> g_gpu_ops;
uint16_t                 Enter(Stage stage) noexcept;
void                     Leave(uint16_t previous) noexcept;
void                     Add(Counter counter, uint64_t count) noexcept;
uint16_t                 BeginOperation(Stage stage, OpKind kind) noexcept;
void                     EndOperation(uint16_t previous) noexcept;
void                     NoteShader(uint64_t hash) noexcept;
void                     NoteSubmit() noexcept;
void                     SetGauge(Gauge gauge, uint64_t value) noexcept;
void Event(EventKind kind, OpKind op, uint64_t shader, uint64_t variant, double ms, std::string_view cause) noexcept;
void Tally(EventKind kind, OpKind op, uint64_t shader, std::string_view cause, std::string_view detail) noexcept;
}

[[nodiscard]] inline bool On() noexcept {
	return Detail::g_on.load(std::memory_order_relaxed);
}

[[nodiscard]] inline bool GpuOps() noexcept {
	return Detail::g_gpu_ops.load(std::memory_order_relaxed);
}

class Scope {
public:
	explicit Scope(Stage stage) noexcept {
		if (On()) [[unlikely]] {
			m_previous = Detail::Enter(stage);
		}
	}
	~Scope() {
		if (m_previous != NoNode) [[unlikely]] {
			Detail::Leave(m_previous);
		}
	}
	Scope(const Scope&)            = delete;
	Scope& operator=(const Scope&) = delete;

private:
	uint16_t m_previous = NoNode;
};

class Operation {
public:
	Operation(Stage stage, OpKind kind) noexcept {
		if (On()) [[unlikely]] {
			m_previous = Detail::BeginOperation(stage, kind);
		}
	}
	~Operation() {
		if (m_previous != NoNode) [[unlikely]] {
			Detail::EndOperation(m_previous);
		}
	}
	Operation(const Operation&)            = delete;
	Operation& operator=(const Operation&) = delete;

private:
	uint16_t m_previous = NoNode;
};

class TimedCount {
public:
	explicit TimedCount(Counter counter) noexcept: m_counter(counter) {
		if (On()) [[unlikely]] {
			m_start = std::chrono::steady_clock::now();
			m_on    = true;
		}
	}
	~TimedCount() {
		if (m_on) [[unlikely]] {
			Detail::Add(m_counter, static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::microseconds>(
			                                                 std::chrono::steady_clock::now() - m_start)
			                                                 .count()));
		}
	}
	TimedCount(const TimedCount&)            = delete;
	TimedCount& operator=(const TimedCount&) = delete;

private:
	std::chrono::steady_clock::time_point m_start;
	Counter                               m_counter;
	bool                                  m_on = false;
};

inline void Count(Counter counter, uint64_t count = 1) noexcept {
	if (On()) [[unlikely]] {
		Detail::Add(counter, count);
	}
}

inline void NoteShader(uint64_t hash) noexcept {
	if (On()) [[unlikely]] {
		Detail::NoteShader(hash);
	}
}

inline void NoteSubmit() noexcept {
	if (On()) [[unlikely]] {
		Detail::NoteSubmit();
	}
}

inline void SetGauge(Gauge gauge, uint64_t value) noexcept {
	if (On()) [[unlikely]] {
		Detail::SetGauge(gauge, value);
	}
}

inline void Event(EventKind kind, OpKind op, uint64_t shader, uint64_t variant, double ms,
                  std::string_view cause) noexcept {
	if (On()) [[unlikely]] {
		Detail::Event(kind, op, shader, variant, ms, cause);
	}
}

inline void Tally(EventKind kind, OpKind op, uint64_t shader, std::string_view cause,
                  std::string_view detail = {}) noexcept {
	if (On()) [[unlikely]] {
		Detail::Tally(kind, op, shader, cause, detail);
	}
}

[[nodiscard]] uint64_t CurrentShader() noexcept;

struct GpuFrame {
	static constexpr size_t TopCount = 5;
	struct Top {
		uint64_t shader = 0;
		double   ms     = 0;
		uint32_t count  = 0;
		GpuOp    op     = GpuOp::Other;
	};
	double   busy_ms  = 0;
	double   span_ms  = 0;
	uint32_t buffers  = 0;
	uint32_t stamps   = 0;
	uint32_t lost     = 0;
	bool     detailed = false;
	double   by[GpuOpCount] {};
	Top      top[TopCount] {};
	uint32_t top_count = 0;
};

class GpuTimer {
public:
	enum class Result { Pending, Ready, Lost };
	virtual ~GpuTimer() = default;
	virtual Result Read(int32_t slot, GpuFrame& frame) = 0;
	virtual void   Abandon(int32_t slot)               = 0;
	virtual void   Collect()                           = 0;
};

void Configure();
bool Start(const std::string& directory, uint32_t gpu_every, uint32_t partial_ms);
void NameThread(const char* name) noexcept;
void Stop();

[[nodiscard]] uint32_t GpuEvery() noexcept;
[[nodiscard]] uint64_t OpenFrame() noexcept;
void                   SetGpuTimer(GpuTimer* timer) noexcept;
void                   EndFrame(int32_t gpu_slot) noexcept;

}

#define KYTY_FRAME_STAGE_CONCAT_IMPL(a, b) a##b
#define KYTY_FRAME_STAGE_CONCAT(a, b)      KYTY_FRAME_STAGE_CONCAT_IMPL(a, b)
#define KYTY_FRAME_STAGE(stage)                                                                    \
	const ::Common::FrameProfile::Scope KYTY_FRAME_STAGE_CONCAT(kyty_frame_stage_, __LINE__)(      \
	    ::Common::FrameProfile::Stage::stage)

#endif
