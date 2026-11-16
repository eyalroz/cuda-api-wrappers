/**
 * @file
 *
 * @brief A test program for the optional_ref implementation.
 *
 * @note this should really not be in the examples directory, it's a unit test.
 */

#include <cuda/api/detail/optional_ref.hpp>

#include <cstdlib>
#include <iostream>
#include <string>
#include <concepts>

[[noreturn]] bool die_(const std::string& message)
{
    std::cerr << message << "\n";
    exit(EXIT_FAILURE);
}


#define REQUIRE(cond_) if (not (cond_)) { die_("Failed at " __FILE__ ":" + std::to_string(__LINE__) + " with " #cond_); }

#define REQUIRE_THROWS_AS(cond_, exception_type_) \
{ \
    try { cond_; } \
    catch(exception_type_ const&) { return; } \
    die_("Expression " #cond_ " did not throw an exception of type " #exception_type_ "."); \
}

void test1()// TEST_CASE("compare const int refs with int refs")
{
    int a = 42;
    int b = 24;
    const int c = 42;

    cuda_::optional_ref<int> ref_a = a;
    cuda_::optional_ref<const int> ref_x;

    REQUIRE(!ref_x);
    REQUIRE(!ref_x.has_value());
    REQUIRE(ref_a != ref_x);
    ref_x.rebind(c);
    REQUIRE(ref_a == ref_x);
    REQUIRE(&*ref_a != &*ref_x);
    ref_x.rebind(b);
    REQUIRE(ref_a != ref_x);
    ref_x.rebind(a);
    REQUIRE(&*ref_a == &*ref_x);
}

void test2() // TEST_CASE("Arrow operator works with objects")
{
    struct A {
        int foo;
        char bar;
    };

    A a{4, '2'};

    cuda_::optional_ref<A> ref{a};
    REQUIRE(ref->foo == 4);
    REQUIRE(ref->bar == '2');
}

void access_throws(cuda_::optional_ref<const int> ref)
{
    REQUIRE_THROWS_AS(ref.value(), cuda_::bad_optional_access);
}

void test3() // TEST_CASE("throw error on using empty optional_ref")
{
    auto ref = cuda_::optional_ref<int>{};
    access_throws(ref);
}

void test4() //TEST_CASE("assign reference")
{
    int a = 0;
    cuda_::optional_ref<int> ref{a};
    REQUIRE(ref == 0);
    *ref = 42;
    REQUIRE(ref == 42);
}

void test5()// TEST_CASE("equality and inequality comparison with optionals")
{
    int a = 12;
    int b = 34;

    cuda_::optional_ref<int> ref_a { a };
    cuda_::optional_ref<int const> ref_ca { a };
    cuda_::optional_ref<int> ref_null { };
    cuda_::optional_ref<int> ref_null2 { cuda_::nullopt };
    cuda_::optional_ref<int const> ref_cnull { };
    cuda_::optional_ref<int const> ref_cnull2 { cuda_::nullopt };

    cuda_::optional<int> opt_a { a };
    cuda_::optional<int const> opt_ca { a };
    cuda_::optional<int> opt_b { b };
    cuda_::optional<int const> opt_cb { b };
    cuda_::optional<int> opt_null { cuda_::nullopt };
    cuda_::optional<int const> opt_cnull { cuda_::nullopt };

    REQUIRE(ref_null == ref_cnull);
    REQUIRE(ref_cnull == ref_null);
    REQUIRE(ref_null2 == ref_cnull2);
    REQUIRE(ref_cnull2 == ref_null2);
    REQUIRE(ref_null == ref_null2);
    REQUIRE(ref_cnull == ref_cnull2);

    REQUIRE(ref_a == opt_a);
    REQUIRE(ref_a == opt_ca);
    REQUIRE(ref_ca == opt_a);
    REQUIRE(ref_ca == opt_ca);
    REQUIRE(ref_a != opt_b);
    REQUIRE(ref_a != opt_cb);
    REQUIRE(ref_ca != opt_b);
    REQUIRE(ref_ca != opt_cb);
    REQUIRE(ref_ca != opt_null);
    REQUIRE(ref_ca != opt_cnull);
    REQUIRE(ref_null == opt_null);
    REQUIRE(ref_null == opt_cnull);
    REQUIRE(ref_cnull == opt_null);
    REQUIRE(ref_cnull == opt_cnull);

    REQUIRE(ref_a == cuda_::optional<int>(a));
    REQUIRE(ref_a == cuda_::optional<int const>(a));
    REQUIRE(ref_ca == cuda_::optional<int>(a));
    REQUIRE(ref_ca == cuda_::optional<int const>(a));
    REQUIRE(ref_a != cuda_::optional<int>(b));
    REQUIRE(ref_a != cuda_::optional<int const>(b));
    REQUIRE(ref_ca != cuda_::optional<int>(b));
    REQUIRE(ref_ca != cuda_::optional<int const>(b));
    REQUIRE(ref_ca != cuda_::optional<int>(cuda_::nullopt));
    REQUIRE(ref_ca != cuda_::optional<int const>(cuda_::nullopt));

    REQUIRE(ref_a == cuda_::optional_ref<const int>(opt_a));
    REQUIRE(ref_a != cuda_::optional_ref<const int>(opt_b));
    REQUIRE(ref_ca == cuda_::optional_ref<const int>(opt_a));
    REQUIRE(ref_ca != cuda_::optional_ref<const int>(opt_b));
    REQUIRE(ref_a == cuda_::optional_ref<int>(opt_a));
    REQUIRE(ref_a != cuda_::optional_ref<int>(opt_b));
    REQUIRE(ref_ca == cuda_::optional_ref<int>(opt_a));
    REQUIRE(ref_ca != cuda_::optional_ref<int>(opt_b));
    REQUIRE(ref_ca != cuda_::optional_ref<int>(cuda_::nullopt));
    REQUIRE(ref_ca != cuda_::optional_ref<int>(cuda_::nullopt));

    REQUIRE(opt_a == ref_a);
    REQUIRE(opt_ca == ref_a);
    REQUIRE(opt_a == ref_ca);
    REQUIRE(opt_ca == ref_ca);
    REQUIRE(opt_b != ref_a);
    REQUIRE(opt_cb != ref_a);
    REQUIRE(opt_b != ref_ca);
    REQUIRE(opt_cb != ref_ca);
    REQUIRE(opt_null != ref_ca);
    REQUIRE(opt_cnull != ref_ca);

    REQUIRE(cuda_::optional<int>(a) == ref_a);
    REQUIRE(cuda_::optional<int const>(a) == ref_a);
    REQUIRE(cuda_::optional<int>(a) == ref_ca);
    REQUIRE(cuda_::optional<int const>(a) == ref_ca);
    REQUIRE(cuda_::optional<int>(b) != ref_a);
    REQUIRE(cuda_::optional<int const>(b) != ref_a);
    REQUIRE(cuda_::optional<int>(b) != ref_ca);
    REQUIRE(cuda_::optional<int const>(b) != ref_ca);
    REQUIRE(cuda_::optional<int>(cuda_::nullopt) == ref_null);
    REQUIRE(cuda_::optional<int const>(cuda_::nullopt) == ref_null);
    REQUIRE(cuda_::optional<int>(cuda_::nullopt) == ref_cnull);
    REQUIRE(cuda_::optional<int const>(cuda_::nullopt) == ref_cnull);
    REQUIRE(cuda_::optional<int>(cuda_::nullopt) != ref_a);
    REQUIRE(cuda_::optional<int const>(cuda_::nullopt) != ref_a);
    REQUIRE(cuda_::optional<int>(cuda_::nullopt) != ref_ca);
    REQUIRE(cuda_::optional<int const>(cuda_::nullopt) != ref_ca);

    REQUIRE(cuda_::optional_ref<const int>(opt_a) == ref_a);
    REQUIRE(cuda_::optional_ref<const int>(opt_b) != ref_a);
    REQUIRE(cuda_::optional_ref<const int>(opt_a) == ref_ca);
    REQUIRE(cuda_::optional_ref<const int>(opt_b) != ref_ca);
    REQUIRE(cuda_::optional_ref<int>(opt_a) == ref_a);
    REQUIRE(cuda_::optional_ref<int>(opt_b) != ref_a);
    REQUIRE(cuda_::optional_ref<int>(opt_a) == ref_ca);
    REQUIRE(cuda_::optional_ref<int>(opt_b) != ref_ca);
    REQUIRE(cuda_::optional_ref<int>(cuda_::nullopt) == ref_null);
    REQUIRE(cuda_::optional_ref<int const>(cuda_::nullopt) == ref_null);
    REQUIRE(cuda_::optional_ref<int>(cuda_::nullopt) == ref_cnull);
    REQUIRE(cuda_::optional_ref<int const>(cuda_::nullopt) == ref_cnull);
    REQUIRE(cuda_::optional_ref<int>(cuda_::nullopt) != ref_a);
    REQUIRE(cuda_::optional_ref<int const>(cuda_::nullopt) != ref_a);
    REQUIRE(cuda_::optional_ref<int>(cuda_::nullopt) != ref_ca);
    REQUIRE(cuda_::optional_ref<int const>(cuda_::nullopt) != ref_ca);
}

void test6()// TEST_CASE("greater-than comparison with optionals")
{
    int a = 12;
    int b = 34;

    cuda_::optional_ref<int> ref_a { a };
    cuda_::optional_ref<int const> ref_ca { a };

    cuda_::optional<int> opt_a { a };
    cuda_::optional<int const> opt_ca { a };
    cuda_::optional<int> opt_b { b };
    cuda_::optional<int const> opt_cb { b };
    cuda_::optional<int> opt_null { cuda_::nullopt };
    cuda_::optional<int const> opt_cnull { cuda_::nullopt };

    REQUIRE(not (ref_a >  opt_a));
    REQUIRE(not (ref_a >  opt_ca));
    REQUIRE(not (ref_ca >  opt_a));
    REQUIRE(not (ref_ca >  opt_ca));
    REQUIRE(ref_a < opt_b);
    REQUIRE(ref_a < opt_cb);
    REQUIRE(ref_ca < opt_b);
    REQUIRE(ref_ca < opt_cb);
    REQUIRE(ref_ca > opt_null);
    REQUIRE(ref_ca > opt_cnull);
    REQUIRE(opt_null < ref_ca);
    REQUIRE(opt_cnull < ref_ca);

    REQUIRE(not (ref_a > cuda_::optional<int>(a)));
    REQUIRE(not (ref_a > cuda_::optional<int const>(a)));
    REQUIRE(not (ref_ca > cuda_::optional<int>(a)));
    REQUIRE(not (ref_ca > cuda_::optional<int const>(a)));
    REQUIRE(not (ref_a > cuda_::optional<int>(b)));
    REQUIRE(not (ref_a > cuda_::optional<int const>(b)));
    REQUIRE(not (ref_ca > cuda_::optional<int>(b)));
    REQUIRE(not (ref_ca > cuda_::optional<int const>(b)));
    REQUIRE(ref_ca > cuda_::optional<int>(cuda_::nullopt));
    REQUIRE(ref_ca > cuda_::optional<int const>(cuda_::nullopt));
    REQUIRE(ref_ca > cuda_::nullopt);
    REQUIRE(ref_ca > cuda_::nullopt);

    REQUIRE(not (ref_a > cuda_::optional_ref<const int>(opt_a)));
    REQUIRE(ref_a < cuda_::optional_ref<const int>(opt_b));
    REQUIRE(not (ref_ca >cuda_::optional_ref<const int>(opt_a)));
    REQUIRE(ref_ca < cuda_::optional_ref<const int>(opt_b));
    REQUIRE(not (ref_a > cuda_::optional_ref<int>(opt_a)));
    REQUIRE(ref_a < cuda_::optional_ref<int>(opt_b));
    REQUIRE(not (ref_ca > cuda_::optional_ref<int>(opt_a)));
    REQUIRE(ref_ca < cuda_::optional_ref<int>(opt_b));
    REQUIRE(ref_ca > cuda_::optional_ref<int>(cuda_::nullopt));
    REQUIRE(not (ref_ca < cuda_::optional_ref<int>(cuda_::nullopt)));
    REQUIRE(ref_ca > cuda_::nullopt);
    REQUIRE(not (ref_ca < cuda_::nullopt));

    REQUIRE(not (opt_a > ref_a));
    REQUIRE(not (opt_ca > ref_a));
    REQUIRE(not (opt_a > ref_ca));
    REQUIRE(not (opt_ca > ref_ca));
    REQUIRE(opt_b > ref_a);
    REQUIRE(opt_cb > ref_a);
    REQUIRE(opt_b > ref_ca);
    REQUIRE(opt_cb > ref_ca);
    REQUIRE(not (opt_null > ref_ca));
    REQUIRE(not (opt_cnull > ref_ca));

    REQUIRE(not (cuda_::optional<int>(a) > ref_a));
    REQUIRE(not (cuda_::optional<int const>(a) > ref_a));
    REQUIRE(not (cuda_::optional<int>(a) > ref_ca));
    REQUIRE(not (cuda_::optional<int const>(a) > ref_ca));
    REQUIRE(cuda_::optional<int>(b) > ref_a);
    REQUIRE(cuda_::optional<int const>(b) > ref_a);
    REQUIRE(cuda_::optional<int>(b) > ref_ca);
    REQUIRE(cuda_::optional<int const>(b) > ref_ca);
    REQUIRE(not (cuda_::optional<int>(cuda_::nullopt) > ref_ca));
    REQUIRE(not (cuda_::optional<int const>(cuda_::nullopt) > ref_ca));

    REQUIRE(not(cuda_::optional_ref<const int>(opt_a) > ref_a));
    REQUIRE(cuda_::optional_ref<const int>(opt_b) > ref_a);
    REQUIRE(not(cuda_::optional_ref<const int>(opt_a) > ref_ca));
    REQUIRE(cuda_::optional_ref<const int>(opt_b) > ref_ca);
    REQUIRE(not (cuda_::optional_ref<int>(opt_a) > ref_a));
    REQUIRE(cuda_::optional_ref<int>(opt_b) > ref_a);
    REQUIRE(not (cuda_::optional_ref<int>(opt_a) > ref_ca));
    REQUIRE(cuda_::optional_ref<int>(opt_b) > ref_ca);
    REQUIRE(not (cuda_::optional_ref<int>(cuda_::nullopt) > ref_ca));
    REQUIRE(not (cuda_::optional_ref<int const>(cuda_::nullopt) > ref_ca));
}

int main()
{
    test1();
    test2();
    test3();
    test4();
    test5();
    test6();
    std::cout << "\nSUCCESS\n";
}