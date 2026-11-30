#if defined(ANYPS5_KYTY)

#include "graphics/host_gpu/renderer/cache/linkedComputeCache.h"

#include "graphics/host_gpu/graphicContext.h"
#include "graphics/host_gpu/renderer/gpuBreadcrumbs.h"
#include "graphics/host_gpu/renderer/pipeline/pipelineManifest.h"
#include "graphics/host_gpu/renderer/pipeline/pipelineStoreFormat.h"
#include "graphics/shader/recompiler/ShaderRecompiler.h"

#include <atomic>
#include <chrono>
#include <fstream>
#include <fmt/format.h>
#include <xxhash.h>

namespace Libs::Graphics {

namespace {

using ShaderRecompiler::IR::IoAll;
using ShaderRecompiler::IR::Reader;
using ShaderRecompiler::IR::Writer;
using ShaderStoreFormat::IoRayTracingMode;
using ShaderStoreFormat::IoStoreModuleInfo;

constexpr uint64_t LinkedFormat = 0x3150434c5954594bull;
constexpr size_t MaxLinkedBytes = 64u << 20;

uint64_t Digest(std::span<const uint8_t> bytes) {
	return XXH3_64bits(bytes.data(), bytes.size());
}

bool MatchesLinkedModule(const LinkedComputeCacheEntry& entry, const ManifestModule& record,
                         const ShaderProgramKey& key, const ShaderRecompiler::CompileOptions& options) {
	const auto& module = entry.module;
	const auto& layout = module.info.bindings;
	if (module.info.stage != ShaderType::Compute || module.info.shader_hash != key.hash || module.info.table_mode ||
	    module.guest_traversal != key.guest_traversal || module.mesh_task || !module.vertex_formats.empty() ||
	    !module.rect_parameters.empty() || entry.plan.stage != key.stage || entry.plan.shader_hash != key.hash ||
	    layout.push_data_start_dword != ShaderRecompiler::IR::PushData::StartFor(record.push_data_cursor, layout.ShaderDataDwords()) ||
	    entry.spirv.size() < 5 || entry.spirv.front() != 0x07230203u || GpuBreadcrumbs::NeedsBvhPaths(module) ||
	    module.rt_mode != RayTracingModuleMode(module.bvh, key.stage, options.native_ray_tracing,
	                                          options.rt_emulation, options.rt_oracle)) return false;
	Writer identity;
	IoAll(identity, key.stage, key.hash, key.user_data_count, key.static_state,
	      layout.push_data_start_dword, module.specialization);
	identity.Raw(record.function_code.data(), record.function_code.size() * sizeof(uint32_t));
	if (module.bvh != ShaderBvh::None) {
		IoAll(identity, module.info, XXH3_64bits(entry.spirv.data(), entry.spirv.size() * sizeof(uint32_t)),
		      XXH3_64bits(nullptr, 0));
		if (module.bvh_paths != 0) IoAll(identity, module.bvh_paths);
	}
	return !identity.failure.Failed() && Digest(identity.bytes) == module.id;
}

}

LinkedComputeCacheKey MakeLinkedComputeCacheKey(const GraphicContext& graphics, const ManifestModule& record,
                                                const ShaderProgramKey& program,
                                                const ShaderRecompiler::CompileOptions& options,
                                                std::span<const uint32_t> caller, bool runtime_stride) {
	const auto path = ShaderStorePath();
	if (path.empty() || record.stage != ShaderType::Compute || record.function_code.empty() || caller.empty() ||
	    ShaderRecompiler::MarkedProgram(program.hash)) return {};
	const auto header = ComputeShaderStoreHeader(graphics);
	if (header.empty()) return {};
	PipelineManifest exact;
	exact.modules.push_back(record);
	const auto recipe = SaveManifest(exact);
	const auto& limits = graphics.GetPhysicalDeviceProperties().limits;
	Writer key;
	IoAll(key, LinkedFormat, header, recipe, program.static_state, program.guest_traversal, runtime_stride,
	      options.wave_size, options.host_subgroup_size, options.user_data_base, options.native_ray_tracing,
	      options.rt_emulation, options.rt_oracle, options.wave_lane_pairs, options.emit_debug_info,
	      options.runtime_buffer_descriptors, options.runtime_sampler_descriptors, options.generic_graphics,
	      options.table_mode, options.plain_mip_stats_variant, GpuBreadcrumbs::PerOperation(),
	      ShaderRecompiler::IR::SharesEmptyBuffers(), limits.maxPerStageDescriptorSamplers, limits.maxDescriptorSetSamplers,
	      static_cast<uint32_t>(caller.size()), static_cast<uint32_t>(options.back_code.size()),
	      static_cast<uint32_t>(options.user_data.size()));
	key.Raw(caller.data(), caller.size_bytes());
	if (!options.back_code.empty()) key.Raw(options.back_code.data(), options.back_code.size_bytes());
	if (!options.user_data.empty()) key.Raw(options.user_data.data(), options.user_data.size_bytes());
	if (key.failure.Failed() || key.bytes.size() > MaxLinkedBytes) return {};
	return {path.parent_path() / (path.stem().native() + std::filesystem::path(".linked-v1").native()) /
	            fmt::format("{:016x}.bin", Digest(key.bytes)), std::move(key.bytes)};
}

std::optional<LinkedComputeCacheEntry> ReadLinkedComputeCache(const LinkedComputeCacheKey& cache,
                                                             const ManifestModule& record,
                                                             const ShaderProgramKey& program,
                                                             const ShaderRecompiler::CompileOptions& options) {
	if (cache.path.empty()) return {};
	std::ifstream stream(cache.path, std::ios::binary | std::ios::ate);
	const auto size = stream.tellg();
	if (size <= static_cast<std::streamoff>(sizeof(uint64_t)) || size > static_cast<std::streamoff>(MaxLinkedBytes)) return {};
	std::vector<uint8_t> bytes(static_cast<size_t>(size) - sizeof(uint64_t));
	uint64_t checksum = 0;
	stream.seekg(0);
	if (!stream.read(reinterpret_cast<char*>(&checksum), sizeof(checksum)) ||
	    !stream.read(reinterpret_cast<char*>(bytes.data()), bytes.size()) || checksum != Digest(bytes)) return {};
	Reader reader {.bytes = bytes, .allocation_budget = MaxLinkedBytes};
	std::vector<uint8_t> key;
	std::vector<uint8_t> plan;
	LinkedComputeCacheEntry entry;
	IoAll(reader, key);
	if (!reader.ok || key != cache.bytes) return {};
	IoAll(reader, plan);
	IoStoreModuleInfo(reader, entry.module);
	IoAll(reader, entry.spirv);
	IoRayTracingMode(reader, entry.module);
	if (!reader.ok || !reader.bytes.empty() || !ShaderRecompiler::IR::LoadResourcePlan(plan, entry.plan) ||
	    !MatchesLinkedModule(entry, record, program, options)) return {};
	entry.module.function_code = record.function_code;
	entry.module.spirv_words = static_cast<uint32_t>(entry.spirv.size());
	return entry;
}

bool WriteLinkedComputeCache(const LinkedComputeCacheKey& cache, const ShaderRecompiler::IR::ResourcePlan& plan,
                             const ShaderModule& module, const std::vector<uint32_t>& spirv) {
	if (cache.path.empty() || module.info.stage != ShaderType::Compute || module.function_code.empty() ||
	    module.plain != nullptr) return false;
	std::vector<uint8_t> plan_bytes;
	ShaderRecompiler::IR::EncodeFailure failure;
	if (!ShaderRecompiler::IR::SaveResourcePlan(plan, plan_bytes, failure)) return false;
	Writer writer;
	IoAll(writer, cache.bytes, plan_bytes);
	IoStoreModuleInfo(writer, module);
	IoAll(writer, spirv);
	IoRayTracingMode(writer, module);
	if (writer.failure.Failed() || writer.bytes.size() > MaxLinkedBytes - sizeof(uint64_t)) return false;
	std::error_code error;
	std::filesystem::create_directories(cache.path.parent_path(), error);
	if (error) return false;
	static std::atomic_uint64_t sequence;
	const auto nonce = std::chrono::steady_clock::now().time_since_epoch().count();
	auto temporary = cache.path;
	temporary += fmt::format(".{}.{}.tmp", nonce, sequence.fetch_add(1, std::memory_order_relaxed));
	const uint64_t checksum = Digest(writer.bytes);
	std::ofstream stream(temporary, std::ios::binary);
	stream.write(reinterpret_cast<const char*>(&checksum), sizeof(checksum));
	stream.write(reinterpret_cast<const char*>(writer.bytes.data()), writer.bytes.size());
	stream.close();
	if (stream) {
		std::filesystem::rename(temporary, cache.path, error);
		if (!error) return true;
	}
	std::filesystem::remove(temporary, error);
	return false;
}

}

#endif
