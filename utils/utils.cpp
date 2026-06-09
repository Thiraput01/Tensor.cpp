#include <algorithm>
#include <cstddef>
#include <random>
#include <vector>

std::vector<float> init_random_vector(int size, float min, float max) {
  std::random_device rd;
  std::mt19937 gen(rd());
  std::uniform_real_distribution<float> dist(min, max);

  std::vector<float> v(size);
  std::generate(v.begin(), v.end(), [&]() { return dist(gen); });
  return v;
}

std::vector<std::vector<float>> init_random_matrix(int rows, int cols,
                                                   float min, float max) {

  std::vector<std::vector<float>> matrix;
  for (std::size_t i = 0; i < rows; ++i) {
    std::vector<float> r = init_random_vector(cols, min, max);
    matrix.push_back(r);
  }
  return matrix;
}