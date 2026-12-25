/**
 * @file
 *
 * @brief Contains the class @ref cuda_::launch_configuration_t and some supporting code.
 *
 * @note Launch configurations are used mostly in `kernel_launch.hpp` , and can be built
 * more easily using @ref launch_config_builer_t from `launch_config_builder.hpp`.
 */

#pragma once
#ifndef CUDA_API_WRAPPERS_LAUNCH_CONFIGURATION_CUH_
#define CUDA_API_WRAPPERS_LAUNCH_CONFIGURATION_CUH_

#include "types.hpp"
#include "detail/safe_arithmetic_cast.hpp"

namespace cuda_ {

///@cond
class device_t;
class event_t;
class kernel_t;
///@endcond

namespace detail {

inline void validate_block_dimensions(grid::block_dimensions_t block_dims)
{
	if (block_dims.volume() == 0) {
		throw std::invalid_argument("Zero-volume grid-of-blocks dimensions provided");
	}
}

inline void validate_grid_dimensions(grid::dimensions_t grid_dims)
{
	if (grid_dims.volume() == 0) {
		throw std::invalid_argument("Zero-volume block dimensions provided");
	}
}

// Note: The reason for the verbose name is the identity of the block and grid dimension types
void validate_block_dimension_compatibility(device_t const& device, grid::block_dimensions_t block_dims);
void validate_block_dimension_compatibility(kernel_t const& kernel, grid::block_dimensions_t block_dims);

void validate_compatibility(kernel_t const& kernel, memory::shared::size_t shared_mem_size);
void validate_compatibility(device_t const& device, memory::shared::size_t shared_mem_size);

void validate_num_parameters(kernel_t const& kernel, size_t num_parameters);
} // namespace detail

#if CUDA_VERSION >= 12000
enum class cluster_scheduling_policy_t {
	default_ = CU_CLUSTER_SCHEDULING_POLICY_DEFAULT,
	spread = CU_CLUSTER_SCHEDULING_POLICY_SPREAD,
	load_balance = CU_CLUSTER_SCHEDULING_POLICY_LOAD_BALANCING
};
#endif

/**
 * The full set of possible configuration parameters for launching a kernel on a GPU.
 *
 * @note Consider using a @ref launch_configuration_builder_t to incrementally construct
 * these structs.
 *
 * @note this structure must be constructed with at least the grid and block dimensions.
 */
struct launch_configuration_t {
	/// Dimensions of the launch grid in blocks, and of the individual blocks in the grid.
	grid::composite_dimensions_t dimensions { grid::dimensions_t{ 0u, 0u, 0u }, grid::block_dimensions_t{ 0u, 0u, 0u } };

	/**
	 * The number of bytes each grid block may use, in addition to the statically-allocated
	 * shared memory data inherent in the compiled kernel.
	 */
	memory::shared::size_t dynamic_shared_memory_size { 0u };

	/**
	 * When true, CUDA's "cooperative launch" mechanism will be used, enabling
	 * more flexible device-wide synchronization capabilities; see CUDA Programming
	 * Guide section C.7, Grid Synchronization. (The section talks about "cooperative
	 * groups", but you should ignore those, as they are simply C++ library constructs and do not
	 * in the compiled code).
	 */
	bool block_cooperation { false };

#if CUDA_VERSION >= 12000
	/**
	 * A kernel thus launched, will not await the completion of any previous launched kernel
	 * before its blocks begin to be scheduled. Rather, its threads will be able to use the
	 * `griddepcontrol.wait` PTX instruction (a.k.a. `cudaGridDependencySynchronize()`) -
	 * at some point during their execution - to actually wait for all previous in-flight
	 * kernels (= kernel grids) to conclude. This allows such a subsequent kernel to
	 * perform independent "preamble" tasks concurrently with the execution of its
	 * antecedents on the stream.
	 */
	bool programmatically_dependent_launch { false };

	/**
	 * If this is specified, the pointed-to event will trigger once all kernel threads
	 * have issued the `griddepcontrol.launch_dependents` instruction (a.k.a. the
	 * `cudaTriggerProgrammaticLaunchCompletion()` function).
	 *
	 * @note This is a non-owning pointer; no @ref event_t is allocated or released
	 * while using this class. Also, the actual CUDA event must be valid and not be reused
	 * or destroyed until the kernel concludes and the event fires.
	 *
	 * @note this field is independent of @ref programmatically_dependent_launch , as it
	 * regards the _conclusion_ of the launched kernel, and future kernels which may depend
	 * on it, rather than the beginning of scheduling of the launched kernel and its
	 * dependence on antecedents.
	 */
	struct programmatic_completion_t {
		event_t* event { nullptr };
		// unsigned flags; WHAT ABOUT THE FLAGS?
		bool trigger_event_at_block_start { true };
#if __cplusplus >= 202002L
        constexpr bool operator==(programmatic_completion_t const&) const noexcept = default;
#endif
	} programmatic_completion;

	/**
	 * When set to true, a GPU-scope memory synchronization will not be sufficient
	 * to establish memory activity order between this kernel and kernels in the default,
	 * or any other, memory synchronization domain - even if those kernels are launched
	 * on the same GPU.
	 */
	bool in_remote_memory_synchronization_domain { false };

	/**
	 * Dimensions of each part in the partition of the grid blocks into clusters, which
	 * can pool their shared memory together.
	 */
	struct clustering_t {
		grid::dimensions_t cluster_dimensions { 1, 1, 1 };
		cluster_scheduling_policy_t scheduling_policy { cluster_scheduling_policy_t::default_ };
#if __cplusplus >= 202002L
        constexpr bool operator==(clustering_t const &) const noexcept = default;
#endif
	} clustering;
#endif // CUDA_VERSION >= 12000

#if __cplusplus >= 202002L
	constexpr bool operator==(launch_configuration_t const&) const noexcept = default;
#endif
public: // non-mutators

	/**
	 * Determine whether the configuration includes launch attributes different than the default
	 * values.
	 *
	 * @note The grid dimensions, block dimensions, and dynamic shared memory size are not
	 * considered launch attributes, and their settings does not affect the result of this method.
	 */
	bool has_nondefault_attributes() const
	{
		if (block_cooperation) { return true; }
#if CUDA_VERSION >= 12000
		return  programmatically_dependent_launch or programmatic_completion.event
			or in_remote_memory_synchronization_domain or clustering.cluster_dimensions != grid::dimensions_t::point();
#else
		return false;
#endif
	}

	// In C++11, an inline initializer for a struct's field costs us a lot
	// of its defaulted constructors; but - we must initialize the shared
	// memory size to 0, as otherwise, people might be tempted to initialize
	// a launch configuration with { num_blocks, num_threads } - and get an
	// uninitialized shared memory size which they did not expect. So,
	// we do have the inline initializers above regardless of the language
	// standard version, and we just have to "pay the price" of spelling things out:
	launch_configuration_t() = delete;
	constexpr launch_configuration_t(launch_configuration_t const&) = default;
	constexpr launch_configuration_t(launch_configuration_t&&) = default;

	/**
	 * Constructors corresponding to the CUDA runtime API's triple-chevron launch
	 * syntax:
	 *
	 *     my_kernel <<< grid_Dims, block_dims, dynamic_shmem_size, my_stream >>> (
	 *         arg1, arg2, arg3, etc);
	 *
	 * ... where the specified aspects of the launch configuration are the dimensions
	 * and the dynamic shared memory size.
	 *
	 * @note The choices of stream and kernel function are _not_ part of the launch
	 * configuration.
	 */
	///@{
	constexpr launch_configuration_t(
		grid::composite_dimensions_t grid_and_block_dimensions,
		memory::shared::size_t dynamic_shared_mem = 0u
	) :
		dimensions{grid_and_block_dimensions},
		dynamic_shared_memory_size{dynamic_shared_mem}
	{ }

	constexpr launch_configuration_t(
		grid::dimensions_t grid_dims,
		grid::dimensions_t block_dims,
		memory::shared::size_t dynamic_shared_mem = 0u
	) : launch_configuration_t( {grid_dims, block_dims}, dynamic_shared_mem) { }

	// A "convenience" delegating ctor to avoid narrowing-conversion warnings when specifying
	// launch configurations as pairs or triplets of numbers
	template <typename I1, typename I2>
	launch_configuration_t(
		I1 grid_size_in_blocks,
		I2 block_size_in_threads,
		memory::shared::size_t dynamic_shared_mem = 0u
	) : launch_configuration_t(
		grid::dimensions_t{detail::safe_arithmetic_cast<grid::dimension_t>(grid_size_in_blocks)},
		grid::dimensions_t{detail::safe_arithmetic_cast<grid::dimension_t>(block_size_in_threads)},
		dynamic_shared_mem)
	{ }
	///@}

	CONSTEXPR_CPP14 launch_configuration_t& operator=(launch_configuration_t const& other) = default;
	CONSTEXPR_CPP14 launch_configuration_t& operator=(launch_configuration_t&&) = default;
};

#if __cplusplus < 202002L
///@cond
constexpr bool operator==(launch_configuration_t const lhs, launch_configuration_t const& rhs) noexcept
{
	return
		lhs.dimensions == rhs.dimensions
	    and lhs.dynamic_shared_memory_size == rhs.dynamic_shared_memory_size
		and lhs.block_cooperation == rhs.block_cooperation
#if CUDA_VERSION >= 12000
		and lhs.programmatically_dependent_launch == rhs.programmatically_dependent_launch
        and lhs.programmatic_completion.event == rhs.programmatic_completion.event
        and lhs.programmatic_completion.trigger_event_at_block_start == rhs.programmatic_completion.trigger_event_at_block_start
        and lhs.in_remote_memory_synchronization_domain == rhs.in_remote_memory_synchronization_domain
		and lhs.clustering.cluster_dimensions == rhs.clustering.cluster_dimensions
		and lhs.clustering.scheduling_policy == rhs.clustering.scheduling_policy
#endif // CUDA_VERSION >= 12000
		;
}

constexpr bool operator!=(launch_configuration_t const lhs, launch_configuration_t const& rhs) noexcept
{
	return not (lhs == rhs);
}
///@endcond
#endif

namespace detail {

// Note: This will not check anything related to the device or the kernel
// with which the launch configuration is to be used
inline void validate(launch_configuration_t const& launch_config) noexcept(false)
{
	validate_block_dimensions(launch_config.dimensions.block);
	validate_grid_dimensions(launch_config.dimensions.grid);
}

inline void validate_compatibility(
	device_t const& device,
	launch_configuration_t launch_config) noexcept(false)
{
	validate(launch_config);
	validate_block_dimension_compatibility(device, launch_config.dimensions.block);
	//  Uncomment if we actually get such checks
	//	validate_grid_dimension_compatibility(device, launch_config.dimensions.grid);
}

void validate_compatibility(
	kernel_t const& kernel,
	launch_configuration_t launch_config) noexcept(false);

void validate_num_parameters(kernel_t const& kernel, size_t num_parameters);

using launch_attribute_index_t = unsigned int;

// ensure we have the same number here as the number of attribute insertions in marsha()
constexpr launch_attribute_index_t maximum_possible_kernel_launch_attributes = 7;

#if CUDA_VERSION >= 12000
// Note: The attribute_storage must have a capacity of maximum_possible_kernel_launch_attributes+1 at least
CUlaunchConfig marshal(
	launch_configuration_t const& config,
	stream::handle_t const stream_handle,
	span<CUlaunchAttribute> attribute_storage) noexcept(true);
#endif // CUDA_VERSION >= 12000

} // namespace detail

} // namespace cuda_

#endif // CUDA_API_WRAPPERS_LAUNCH_CONFIGURATION_CUH_
