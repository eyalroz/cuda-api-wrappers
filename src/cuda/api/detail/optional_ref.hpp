/**
 * @file
 *
 * @brief An implementation of a simplistic optional-reference class
 * (as optional<T&> is problematic semantically, and also probably not
 * supported by this library's simplistic @ref optional implementation)
 *
 */
#ifndef CUDA_API_WRAPPERS_OPTIONAL_REF_HPP_
#define CUDA_API_WRAPPERS_OPTIONAL_REF_HPP_

#include "optional.hpp"

#include <memory>
#include <type_traits>
#if __cplusplus >= 202002L
#include <compare>
#endif

#ifdef _MSC_VER
/*
 * Microsoft Visual C++ (upto v2017) does not support the C++
 * keywords `and`, `or` and `not`. Apparently, the following
 * include is a work-around.
 */
#include <ciso646>
#endif

#ifndef OPTREF_CONSTEXPR_CPP14
#if __cplusplus >= 201402L
#define OPTREF_CONSTEXPR_CPP14 constexpr
#else
#define OPTREF_CONSTEXPR_CPP14
#endif
#endif

#ifndef OPTREF_CONSTEXPR_CPP17
#if __cplusplus >= 201712L
#define OPTREF_CONSTEXPR_CPP17 constexpr
#else
#define OPTREF_CONSTEXPR_CPP17
#endif
#endif

#ifndef OPTREF_CONSTEXPR_CPP20
#if __cplusplus >= 202002L
#define OPTREF_CONSTEXPR_CPP20 constexpr
#else
#define OPTREF_CONSTEXPR_CPP20
#endif
#endif

namespace cuda_ {

template <typename T> class optional_ref;

namespace detail {
template <typename T, typename U> constexpr bool less   (T const&, U const&);
template <typename T, typename U> constexpr bool equal  (T const&, U const&);
template <typename T, typename U> constexpr bool greater(T const&, U const&);

template <template<typename...> class,   typename...  > struct is_instantiation : std::false_type {};
template <template<typename...> class U, typename... T> struct is_instantiation<U, U<T...>> : std::true_type {};

template <typename T>
using is_optional_like = std::integral_constant<bool,
	is_instantiation<optional,     T>::value or
	is_instantiation<optional_ref, T>::value>;

template <typename T>
using is_optional_like_without_ref = is_optional_like<typename std::remove_reference<T>::type>;

template <bool Condition, typename T = void>
using enable_if_t = typename std::enable_if<Condition, T>::type;

} // namespace detail

/**
 * A non-owning reference type which also has a disengaged state, i.e.
 * the non-owning equivalent of a @ref optional .
 *
 * @note This class would typically be passed by value. It's not a problem
 * to pass it by reference, but remember that its "bottom line" semantics
 * are that of a reference and there is no reference-to-reference.
 *
 * @note move semantics for @tparam T are not supported. There are therefore
 * no methods taking or returning `T&&`.
 *
 * @tparam T the reference type, without the reference itself. This means
 * that if T is const, it's the equivalent of a `const&`. The const-ness of
 * an optional_ref value itself only regards whether one can set it to refer
 * to a different value.
 */
template<typename T>
class optional_ref {
	static_assert(not std::is_reference<T>::value, "one cannot have a reference-to-a-reference");
	static_assert(not std::is_same<typename std::remove_cv<T>::type, void>::value, "one cannot have a reference to void");
	static_assert(not detail::is_instantiation<optional_ref, T>::value, "one cannot have a reference-to-a-reference");
	// TODO: Prevent T from being an optional, optional_ref or references wrapper.
public:
	using value_type = T;
	using reference = T&;
	using pointer = T*;

	template<typename> friend class optional_ref;

	constexpr optional_ref() noexcept: ptr_(nullptr) { }
	constexpr optional_ref(T& v) noexcept : ptr_(&v) { }
	constexpr optional_ref(optional_ref const& other) = default;
	constexpr optional_ref(optional_ref&& other) noexcept : ptr_(other.ptr_) { }
	template<typename U, typename = detail::enable_if_t<std::is_convertible<U*, T*>::value>>
	constexpr optional_ref(optional_ref<U> const& other) noexcept : ptr_(other.ptr_) { }

	optional_ref(nullopt_t) noexcept : ptr_(nullptr) { }

	// TODO: Can I somehow get rid of this duplication? If I just keep the const& ctor, I'll get
	// a compilation error with non-const T types, as the optional's pointer will be accessible as U const*
	template<typename U, typename = detail::enable_if_t<std::is_convertible<U*, T*>::value>>
	constexpr optional_ref(optional<U>& other) noexcept : ptr_(other ? std::addressof(*other) : nullptr) { }
	template<typename U, typename = detail::enable_if_t<std::is_convertible<U*, T*>::value>>
	constexpr optional_ref(optional<U> const& other) noexcept : ptr_(other ? std::addressof(*other) : nullptr) { }

	// Unlike regular references, this type cannot extend the life of the value held by an rvalue optional; so we
	// offer no constructor of the form: optional_ref(optional<U> && other)

	OPTREF_CONSTEXPR_CPP20 ~optional_ref() noexcept = default;

	constexpr bool has_value() const noexcept { return ptr_ != nullptr; }
	void reset() noexcept { ptr_ = nullptr; }
	void rebind(T& v) noexcept { ptr_ = std::addressof(v); }

	friend void swap(optional_ref& a, optional_ref& b) = delete;

	// Note: References are always const, i.e. don't get rebound - independently
	// of whether the are ref-to-const or refs-to-non-const
	OPTREF_CONSTEXPR_CPP14 T& value() const
	{
		if (has_value()) { return *ptr_; }
		throw bad_optional_access{};
	}
	OPTREF_CONSTEXPR_CPP14 T& value_or(T& fallback_ref) noexcept { return has_value() ? *ptr_ : fallback_ref; }
	// Note: No get(), as std::optional doesn't have it


	// Assignment with optional-references creates ambiguity, since it's not obvious whether we assign
	// the referred-to-value, or make one optional refer to the same value as another optional. So,
	// instead of confusing - we preclude it altogether. You can use @ref rebind() instead.
	optional_ref& operator=(optional_ref const& other) = delete;
	optional_ref& operator=(optional_ref&& other) = delete;
	optional_ref& operator=(T const& value) = delete;
	optional_ref& operator=(T&& value) = delete;

	OPTREF_CONSTEXPR_CPP14 T& operator*() const { return value(); }
	OPTREF_CONSTEXPR_CPP14 T* operator->() const { return &(value()); }
	explicit constexpr operator bool() const noexcept { return has_value(); }

	// Note: hidden friend comparisons - so that optional_ref conversions don't "infect"
	// other comparison resolutions, when no side is an optional_ref already
	// (see https://www.justsoftwaresolutions.co.uk/cplusplus/hidden-friends.html )

	template <typename U> friend constexpr bool operator==(optional_ref const& lhs, U const& rhs) { return detail::equal(lhs, rhs); }
	template <typename U> friend constexpr bool operator!=(optional_ref const& lhs, U const& rhs) { return not detail::equal(lhs, rhs); }
	template <typename U> friend constexpr bool operator< (optional_ref const& lhs, U const& rhs) { return detail::less(lhs, rhs); }
	template <typename U> friend constexpr bool operator<=(optional_ref const& lhs, U const& rhs) { return detail::less(lhs, rhs) or detail::equal(lhs, rhs); }
	template <typename U> friend constexpr bool operator> (optional_ref const& lhs, U const& rhs) { return detail::greater(lhs, rhs); }
	template <typename U> friend constexpr bool operator>=(optional_ref const& lhs, U const& rhs) { return detail::greater(lhs, rhs) or detail::equal(lhs, rhs); }

#if __cplusplus >= 202002L
	template <std::three_way_comparable_with<T> U>
	friend constexpr std::compare_three_way_result_t<T, U> operator<=>(optional_ref const& lhs, optional_ref<U> const& rhs) noexcept
	{
		return detail::less(lhs, rhs) ? std::strong_ordering::less :
			(detail::equal(lhs, rhs) ? std::strong_ordering::equal : std::strong_ordering::greater);
	}
	template <std::three_way_comparable_with<T> U>
	friend constexpr std::strong_ordering operator<=>(optional_ref const& lhs, optional<U> rhs) noexcept
	{
		// TODO: will this accept a delegation to the previous operator<=> ?
		return detail::less(lhs, rhs) ? std::strong_ordering::less :
			(detail::equal(lhs, rhs) ? std::strong_ordering::equal : std::strong_ordering::greater);
	}
	friend constexpr std::strong_ordering operator<=>(optional_ref const& lhs, nullopt_t) noexcept
	{
		return lhs ? std::strong_ordering::greater : std::strong_ordering::equal;
	}
#endif //  __cplusplus >= 202002L

	// We need to explicitly declare the comparisons with optional's and nullopt's, as otherwise, the similar,
	// but reversed order, operators provided by the optional implementation kick in, and mis-handle the optional_ref
	//
	// Q: Why can't we delegate to the previous definitions of the operators instead of repeating their logic?
	// A: The compiler doesn't like it, claims that we haven't defined the operators yet
	template <typename U> friend constexpr bool operator==(optional_ref const& lhs, optional<U> const& rhs) { return detail::equal(lhs, rhs); }
	template <typename U> friend constexpr bool operator!=(optional_ref const& lhs, optional<U> const& rhs) { return not detail::equal(lhs, rhs); }
	template <typename U> friend constexpr bool operator< (optional_ref const& lhs, optional<U> const& rhs) { return detail::less(lhs, rhs); }
	template <typename U> friend constexpr bool operator<=(optional_ref const& lhs, optional<U> const& rhs) { return detail::less(lhs, rhs) or detail::equal(lhs, rhs); }
	template <typename U> friend constexpr bool operator> (optional_ref const& lhs, optional<U> const& rhs) { return detail::greater(lhs, rhs); }
	template <typename U> friend constexpr bool operator>=(optional_ref const& lhs, optional<U> const& rhs) { return detail::greater(lhs, rhs) or detail::equal(lhs, rhs); }

	friend constexpr bool operator==(optional_ref const& lhs, nullopt_t const&) { return not lhs.has_value(); }
	friend constexpr bool operator!=(optional_ref const& lhs, nullopt_t const&) { return lhs.has_value(); }
	friend constexpr bool operator< (optional_ref const&,     nullopt_t const&) { return false; }
	friend constexpr bool operator<=(optional_ref const& lhs, nullopt_t const&) { return not lhs.has_value(); }
	friend constexpr bool operator> (optional_ref const& lhs, nullopt_t const&) { return lhs.has_value(); }
	friend constexpr bool operator>=(optional_ref const&,     nullopt_t const&) { return true; }

	// Comparison parameter order reversals
	template <typename U, typename = detail::enable_if_t<not detail::is_optional_like_without_ref<U>::value>>
	friend constexpr bool operator==(U const& lhs, optional_ref const& rhs) { return rhs == lhs; }
	template <typename U, typename = detail::enable_if_t<not detail::is_optional_like_without_ref<U>::value>>
	friend constexpr bool operator!=(U const& lhs, optional_ref const& rhs) { return rhs != lhs; }
	template <typename U, typename = detail::enable_if_t<not detail::is_optional_like_without_ref<U>::value>>
	friend constexpr bool operator< (U const& lhs, optional_ref const& rhs) { return rhs >  lhs; }
	template <typename U, typename = detail::enable_if_t<not detail::is_optional_like_without_ref<U>::value>>
	friend constexpr bool operator<=(U const& lhs, optional_ref const& rhs) { return rhs >= lhs; }
	template <typename U, typename = detail::enable_if_t<not detail::is_optional_like_without_ref<U>::value>>
	friend constexpr bool operator> (U const& lhs, optional_ref const& rhs) { return rhs <  lhs; }
	template <typename U, typename = detail::enable_if_t<not detail::is_optional_like_without_ref<U>::value>>
	friend constexpr bool operator>=(U const& lhs, optional_ref const& rhs) { return rhs <= lhs; }

	template <typename U> friend constexpr bool operator==(optional<U> const& lhs, optional_ref const& rhs) { return rhs == lhs; }
	template <typename U> friend constexpr bool operator!=(optional<U> const& lhs, optional_ref const& rhs) { return rhs != lhs; }
	template <typename U> friend constexpr bool operator< (optional<U> const& lhs, optional_ref const& rhs) { return rhs >  lhs; }
	template <typename U> friend constexpr bool operator<=(optional<U> const& lhs, optional_ref const& rhs) { return rhs >= lhs; }
	template <typename U> friend constexpr bool operator> (optional<U> const& lhs, optional_ref const& rhs) { return rhs <  lhs; }
	template <typename U> friend constexpr bool operator>=(optional<U> const& lhs, optional_ref const& rhs) { return rhs <= lhs; }

	// TODO:
	// 1. Consider adding an iterator class and begin() and end() methods, like in C++26
	// 2. Consider adding and_then, transform and or_else monadic methods, like in C++23

protected:
	T* ptr_;
}; // class optional_ref

namespace detail {

using std::false_type;
using std::true_type;

enum class comparison_kind { equal, less, greater };

template <comparison_kind Kind> using kind_constant = std::integral_constant<comparison_kind, Kind>;
using equal_type = kind_constant<comparison_kind::equal>;
using less_type = kind_constant<comparison_kind::less>;
using greater_type = kind_constant<comparison_kind::greater>;

template <typename T, typename U> constexpr bool apply_comparison_op(false_type, false_type, equal_type,   T const& lhs, U const& rhs) noexcept { return lhs == rhs; }
template <typename T, typename U> constexpr bool apply_comparison_op(false_type, false_type, less_type,    T const& lhs, U const& rhs) noexcept { return lhs <  rhs; }
template <typename T, typename U> constexpr bool apply_comparison_op(false_type, false_type, greater_type, T const& lhs, U const& rhs) noexcept { return lhs >  rhs; }
template <typename T, typename U, comparison_kind Kind>
constexpr bool apply_comparison_op(true_type, false_type, kind_constant<Kind>, T const& lhs, U const& rhs) noexcept
{
	return lhs.has_value() ?
		apply_comparison_op(false_type{}, false_type{}, kind_constant<Kind>{}, *lhs, rhs) :
		(Kind == comparison_kind::less);
}

template <typename T, typename U, comparison_kind Kind>
constexpr bool apply_comparison_op(false_type, true_type, kind_constant<Kind>, T const& lhs, U const& rhs) noexcept
{
	return rhs.has_value() ?
		apply_comparison_op(false_type{}, false_type{}, kind_constant<Kind>{}, lhs, *rhs) :
		(Kind == comparison_kind::greater);
}

template <typename T, typename U, comparison_kind Kind>
constexpr bool apply_comparison_op(true_type, true_type, kind_constant<Kind>, T const& lhs, U const& rhs) noexcept
{
	return lhs.has_value() ?
		apply_comparison_op(false_type{}, true_type{}, kind_constant<Kind>{}, *lhs, rhs) :
		(Kind == (rhs.has_value() ? comparison_kind::less : comparison_kind::equal));
}

template <typename T, typename U, comparison_kind Kind>
constexpr bool apply_comparison_op(kind_constant<Kind>, T const& lhs, U const& rhs) noexcept
{
	return apply_comparison_op(
		is_optional_like_without_ref<T>{},
		is_optional_like_without_ref<U>{},
		kind_constant<Kind>{}, lhs, rhs);
}

template <typename T, typename U> constexpr bool less   (T const& lhs, U const& rhs) { return apply_comparison_op(less_type{},    lhs, rhs); }
template <typename T, typename U> constexpr bool equal  (T const& lhs, U const& rhs) { return apply_comparison_op(equal_type{},   lhs, rhs); }
template <typename T, typename U> constexpr bool greater(T const& lhs, U const& rhs) { return apply_comparison_op(greater_type{}, lhs, rhs); }

} // namespace detail

} // namespace cuda_

#endif //CUDA_API_WRAPPERS_OPTIONAL_REF_HPP_

