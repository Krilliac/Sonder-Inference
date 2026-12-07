// doctest main for the standalone scheduler build only; the integrated build
// links the root project's shared sonder_doctest_main.
#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <ostream>  // MSVC: doctest stringifies string_view and needs the full ostream
#include <doctest/doctest.h>
