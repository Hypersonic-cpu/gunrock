#include <gunrock/algorithms/algorithms.hxx>

using namespace gunrock;
using namespace memory;

void mtx2bin(int num_arguments, char** argument_array) {
  if (num_arguments != 2 && num_arguments != 3) {
    std::cerr << "Usage: " << argument_array[0] << " <input.mtx> [output.csr]"
              << std::endl;
    exit(EXIT_FAILURE);
  }

  // --
  // Define types

  using vertex_t = int;
  using edge_t = int;
  using weight_t = float;

  // --
  // IO

  std::string inpath = argument_array[1];
  std::string outpath = num_arguments == 3 ? argument_array[2] : inpath + ".csr";
  if (!util::is_binary_csr(outpath) || inpath == outpath) {
    std::cerr << "Error: output must be a separate .csr file" << std::endl;
    exit(EXIT_FAILURE);
  }

  io::matrix_market_t<vertex_t, edge_t, weight_t> mm;
  auto [properties, coo] = mm.load(inpath);

  format::csr_t<memory_space_t::device, vertex_t, edge_t, weight_t> csr;
  csr.from_coo(coo);

  std::cout << "csr.number_of_rows     = " << csr.number_of_rows << std::endl;
  std::cout << "csr.number_of_columns  = " << csr.number_of_columns
            << std::endl;
  std::cout << "csr.number_of_nonzeros = " << csr.number_of_nonzeros
            << std::endl;
  std::cout << "writing to             = " << outpath << std::endl;

  csr.write_binary(outpath);
}

int main(int argc, char** argv) {
  mtx2bin(argc, argv);
}
