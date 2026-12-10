// 2zw: batched server over neuronx-cc 2.29 libpwp_sim.so (PWPSim::Simulator), the compiler's own model of ACT numerics.
// Protocol (stdin -> stdout, little-endian): request = u32 name_len, name, u8 mode, u8 use_table, f32 a, f32 b, f32 c,
// u32 n, n x f32;  mode 0: y[i] = simulate(name, x[i], a, use_table)  (scalar entry point)
//                  mode 1: simulate(name, x, y, a, b, c, n, use_table)  (array entry point)
// reply = u32 status (0 ok, 1 error) + u32 n + n x f32 (status 1: u32 len + message). EOF ends the server.
#include <string>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <vector>
#include <new>
#include <stdexcept>
namespace PWPSim {
class Simulator {
 public:
  Simulator(const std::string& path);
  float simulate(const std::string& func, float x, float p, bool b);
  void simulate(const std::string& func, float* in, float* out, float a, float b, float c, unsigned n, bool t);
 private:
  char pad_[1 << 20];
};
}
static bool rd(void* p, size_t n) { return std::fread(p, 1, n, stdin) == n; }
static void wr(const void* p, size_t n) { std::fwrite(p, 1, n, stdout); }
int main(int argc, char** argv) {
  void* mem = std::malloc(sizeof(PWPSim::Simulator));
  PWPSim::Simulator* s = new (mem) PWPSim::Simulator(std::string(argv[1]));
  for (;;) {
    uint32_t nl; if (!rd(&nl, 4)) return 0;
    std::string name(nl, '\0'); rd(&name[0], nl);
    uint8_t mode, ut; float a, b, c; uint32_t n; rd(&mode, 1); rd(&ut, 1); rd(&a, 4); rd(&b, 4); rd(&c, 4); rd(&n, 4);
    std::vector<float> x(n), y(n); rd(x.data(), 4 * (size_t)n);
    try {
      if (mode == 0) for (uint32_t i = 0; i < n; ++i) y[i] = s->simulate(name, x[i], a, ut != 0);
      else s->simulate(name, x.data(), y.data(), a, b, c, n, ut != 0);
      uint32_t st = 0; wr(&st, 4); wr(&n, 4); wr(y.data(), 4 * (size_t)n);
    } catch (const std::exception& e) {
      uint32_t st = 1; std::string m = e.what(); uint32_t ml = m.size(); wr(&st, 4); wr(&ml, 4); wr(m.data(), ml);
    }
    std::fflush(stdout);
  }
}
