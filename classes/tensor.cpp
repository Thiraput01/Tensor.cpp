#include <cmath>
#include <cstddef>
#include <functional>
#include <memory>
#include <stdexcept>
#include <vector>

class Tensor : public std::enable_shared_from_this<Tensor> {
private:
  std::vector<float> _data;
  std::vector<std::size_t> _shape;
  std::vector<float> _grad;
  std::function<void(const std::vector<float> &)> _gradfn;
  std::vector<std::shared_ptr<Tensor>> _parents;
  bool _requires_grad;

  void _backward() {
    if (!_requires_grad) {
      return;
    }

    if (_gradfn) {
      _gradfn(_grad);
    }

    for (std::size_t i = 0; i < _parents.size(); ++i) {
      _parents[i]->_backward();
    }
  }

public:
  // Constructer ==============
  // Scaler value
  Tensor(float data,
         std::function<void(const std::vector<float> &)> grad_fn = nullptr,
         std::vector<std::shared_ptr<Tensor>> parents = {},
         bool requires_grad = false)
      : _data{data}, _shape{}, _grad{}, _gradfn{grad_fn}, _parents{parents},
        _requires_grad{requires_grad} {
    if (_requires_grad) {
      zero_grad();
    }
  }

  // 1D Tensor
  Tensor(std::vector<float> data,
         std::function<void(const std::vector<float> &)> grad_fn = nullptr,
         std::vector<std::shared_ptr<Tensor>> parents = {},
         bool requires_grad = false)
      : _data{data}, _shape{data.size()}, _grad{}, _gradfn{grad_fn},
        _parents{parents}, _requires_grad{requires_grad} {
    if (_requires_grad) {
      zero_grad();
    }
  }

  // 2D Tensor
  Tensor(std::vector<std::vector<float>> data,
         std::function<void(const std::vector<float> &)> grad_fn = nullptr,
         std::vector<std::shared_ptr<Tensor>> parents = {},
         bool requires_grad = false)
      : _data{}, _shape{data.size()}, _grad{}, _gradfn{grad_fn},
        _parents{parents}, _requires_grad{requires_grad} {
    if (data.empty() || data[0].empty()) {
      throw std::invalid_argument("Tensor cannot be empty");
    }

    std::size_t rows = data.size();
    std::size_t cols = data[0].size();

    _shape = {rows, cols};

    for (std::size_t i = 0; i < rows; ++i) {
      if (data[i].size() != cols) {
        throw std::invalid_argument("Inconsistent dimensions!");
      }

      for (std::size_t j = 0; j < cols; ++j) {
        _data.push_back(data[i][j]);
      }
    }

    if (_requires_grad) {
      zero_grad();
    }
  }

  // Static Factory
  static std::shared_ptr<Tensor> create(std::vector<float> data,
                                        bool requires_grad = false) {
    return std::make_shared<Tensor>(
        data, nullptr, std::vector<std::shared_ptr<Tensor>>{}, requires_grad);
  }

  static std::shared_ptr<Tensor> create(std::vector<std::vector<float>> data,
                                        bool requires_grad = false) {
    return std::make_shared<Tensor>(
        data, nullptr, std::vector<std::shared_ptr<Tensor>>{}, requires_grad);
  }
  // Methods ==============
  // Get Item (scalar)
  float &item() {
    if (_data.size() != 1) {
      throw std::runtime_error("item() requires exactly 1 element");
    }
    return _data[0];
  }

  // Index addressing (1D)
  float &operator()(std::size_t i) {
    if (_shape.size() != 1) {
      throw std::invalid_argument("Single index works for 1D tensor");
    }

    if (i >= _shape[0]) {
      throw std::out_of_range("Index out of range");
    }
    return _data[i];
  }

  // 2D
  float &operator()(std::size_t i, std::size_t j) {
    if (_shape.size() != 2) {
      throw std::invalid_argument("Indexing i, j works only on 2D tensor");
    }

    if (i >= _shape[0] || j >= _shape[1]) {
      throw std::out_of_range("Index out of range");
    }
    // on M x N matrix -> data[i][j] = i*N + j
    return _data[i * _shape[1] + j];
  }

  // Utils
  const std::vector<std::size_t> &shape() { return _shape; }
  const bool &requires_grad() { return _requires_grad; }
  const std::vector<float> &grad() { return _grad; }

  // Accumulate gradients
  void add_to_grad(const std::vector<float> &grad_update) {
    if (!_requires_grad) {
      return;
    }

    if (_grad.size() != grad_update.size()) {
      throw std::runtime_error("Gradient shape mismatch");
    }

    for (std::size_t i = 0; i < _grad.size(); ++i) {
      _grad[i] += grad_update[i];
    }
  }

  // Zero grad
  void zero_grad() { _grad = std::vector<float>(_data.size(), 0.0f); }

  // BACK PROP ====================
  void backward() {
    if (!_requires_grad) {
      throw std::runtime_error("No grad enabled");
    }

    // Backward can be only called on scalar
    if (_shape.size() != 0) {
      throw std::runtime_error(
          "Grad can be only calculated for scalar outputs");
    }

    _grad = {1.0f};
    _backward();
  }

  // Optimizer ====================
  void sgd_step(float &learning_rate, float &batch_size) {
    if (!_requires_grad) {
      return;
    }

    if (_data.size() != grad().size()) {
      throw std::runtime_error("Shape mismatch during optimization");
    }

    for (std::size_t i = 0; i < _data.size(); ++i) {
      _data[i] -= learning_rate * (_grad[i] / batch_size);
    }
  }

  // Tensor Operations ============
  std::shared_ptr<Tensor> operator+(std::shared_ptr<Tensor> other) {
    // scaler + scaler
    if (_shape.size() == 0 && other->shape().size() == 0) {
      float res = item() + other->item();

      // grad
      if (_requires_grad || other->requires_grad()) {
        std::shared_ptr<Tensor> self = shared_from_this();
        std::vector<std::shared_ptr<Tensor>> parents{self, other};
        std::function<void(const std::vector<float> &)> grad_fn =
            [self, other](const std::vector<float> &grad_output) {
              self->add_to_grad({grad_output[0]});
              other->add_to_grad({grad_output[0]});
            };

        return std::make_shared<Tensor>(res, grad_fn, parents, true);
      }
      return std::make_shared<Tensor>(res);
    }

    // scaler + 1D -> boardcast
    if (_shape.size() == 0 && other->shape().size() == 1) {
      std::vector<float> res;
      for (std::size_t i = 0; i < other->shape()[0]; ++i) {
        res.push_back(item() + (*other)(i));
      }
      // grad
      if (_requires_grad || other->requires_grad()) {
        std::shared_ptr<Tensor> self = shared_from_this();
        std::vector<std::shared_ptr<Tensor>> parents{self, other};
        std::function<void(const std::vector<float> &)> grad_fn =
            [self, other](const std::vector<float> &grad_output) {
              // self -> accumulate grad and return scalar
              float grad_self = 0;
              for (std::size_t i = 0; i < grad_output.size(); ++i) {
                grad_self += grad_output[i];
              }
              self->add_to_grad({grad_self});

              // other -> return vector of [g1, ..., gn]
              other->add_to_grad(grad_output);
            };

        return std::make_shared<Tensor>(res, grad_fn, parents, true);
      }
      return std::make_shared<Tensor>(res);
    }

    // scaler + 2D -> boardcast
    if (_shape.size() == 0 && other->shape().size() == 2) {
      std::vector<std::vector<float>> res;
      for (std::size_t i = 0; i < other->shape()[0]; ++i) {
        std::vector<float> res_i;
        for (std::size_t j = 0; j < other->shape()[1]; ++j) {
          res_i.push_back(item() + (*other)(i, j));
        }
        res.push_back(res_i);
      }

      // grad
      if (_requires_grad || other->requires_grad()) {
        std::shared_ptr<Tensor> self = shared_from_this();
        std::vector<std::shared_ptr<Tensor>> parents{self, other};
        std::function<void(const std::vector<float> &)> grad_fn =
            [self, other](const std::vector<float> &grad_output) {
              // self -> accumulate grad and return scalar
              float grad_self = 0;
              for (std::size_t i = 0; i < grad_output.size(); ++i) {
                grad_self += grad_output[i];
              }
              self->add_to_grad({grad_self});

              // other -> return vector of [g1, ..., gn]
              other->add_to_grad(grad_output);
            };

        return std::make_shared<Tensor>(res, grad_fn, parents, true);
      }
      return std::make_shared<Tensor>(res);
    }

    // 1D + scaler
    if (_shape.size() == 1 && other->shape().size() == 0) {
      std::vector<float> res;
      for (std::size_t i = 0; i < _shape[0]; ++i) {
        res.push_back(operator()(i) + other->item());
      }

      // grad
      if (_requires_grad || other->requires_grad()) {
        std::shared_ptr<Tensor> self = shared_from_this();
        std::vector<std::shared_ptr<Tensor>> parents{self, other};
        std::function<void(const std::vector<float> &)> grad_fn =
            [self, other](const std::vector<float> &grad_output) {
              // self -> return vector
              self->add_to_grad(grad_output);
              // other -> accumulate and return
              float grad_other = 0;
              for (size_t i = 0; i < grad_output.size(); ++i) {
                grad_other += grad_output[i];
              }
              other->add_to_grad({grad_other});
            };

        return std::make_shared<Tensor>(res, grad_fn, parents, true);
      }
      return std::make_shared<Tensor>(res);
    }

    // 2D + scaler
    if (_shape.size() == 2 && other->shape().size() == 0) {
      std::vector<std::vector<float>> res;
      for (std::size_t i = 0; i < _shape[0]; ++i) {
        std::vector<float> res_i;
        for (std::size_t j = 0; j < _shape[1]; ++j) {
          res_i.push_back(operator()(i, j) + other->item());
        }
        res.push_back(res_i);
      }

      // grad
      if (_requires_grad || other->requires_grad()) {
        std::shared_ptr<Tensor> self = shared_from_this();
        std::vector<std::shared_ptr<Tensor>> parents{self, other};
        std::function<void(const std::vector<float> &)> grad_fn =
            [self, other](const std::vector<float> &grad_output) {
              // self -> return vector
              self->add_to_grad(grad_output);
              // other -> accumulate and return
              float grad_other = 0;
              for (size_t i = 0; i < grad_output.size(); ++i) {
                grad_other += grad_output[i];
              }
              other->add_to_grad({grad_other});
            };

        return std::make_shared<Tensor>(res, grad_fn, parents, true);
      }
      return std::make_shared<Tensor>(res);
    }

    // 1D + 1D
    if (_shape[0] != other->shape()[0]) {
      throw std::invalid_argument("First dimension are not equal");
    }

    if (_shape.size() != other->shape().size()) {
      throw std::invalid_argument("Tensor dimension mismatch");
    }

    std::vector<float> res;
    for (std::size_t i = 0; i < _shape[0]; ++i) {
      res.push_back(operator()(i) + (*other)(i));
    }

    // grad
    if (_requires_grad || other->requires_grad()) {
      std::shared_ptr<Tensor> self = shared_from_this();
      std::vector<std::shared_ptr<Tensor>> parents{self, other};
      std::function<void(const std::vector<float> &)> grad_fn =
          [self, other](const std::vector<float> &grad_output) {
            self->add_to_grad(grad_output);
            other->add_to_grad(grad_output);
          };

      return std::make_shared<Tensor>(res, grad_fn, parents, true);
    }

    return std::make_shared<Tensor>(res);
  }

  std::shared_ptr<Tensor> operator*(std::shared_ptr<Tensor> other) {
    if (_shape.size() == 0 || other->shape().size() == 0) {
      throw std::invalid_argument(
          "Should be at least 1D tensor to perform mathmul");
    }

    if (_shape[_shape.size() - 1] != other->shape()[0]) {
      throw std::invalid_argument("Dimension mismatched");
    }

    // 1D x 1D = float
    if (_shape.size() == 1 && other->shape().size() == 1) {
      float res = 0;
      for (std::size_t i = 0; i < _shape[0]; ++i) {
        res += (operator()(i) * (*other)(i));
      }

      // grad
      if (_requires_grad || other->requires_grad()) {
        std::shared_ptr<Tensor> self = shared_from_this();
        std::vector<std::shared_ptr<Tensor>> parents{self, other};
        std::function<void(const std::vector<float> &)> grad_fn =
            [self, other](const std::vector<float> &grad_output) {
              std::vector<float> grad_self;
              std::vector<float> grad_other;
              for (std::size_t i = 0; i < self->shape()[0]; ++i) {
                grad_self.push_back((*other)(i)*grad_output[0]);
                grad_other.push_back((*self)(i)*grad_output[0]);
              }
              self->add_to_grad(grad_self);
              other->add_to_grad(grad_other);
            };

        return std::make_shared<Tensor>(res, grad_fn, parents, true);
      }
      return std::make_shared<Tensor>(res);
    }

    // 2D x 1D
    if (_shape.size() == 2 && other->shape().size() == 1) {
      std::vector<float> res;
      for (std::size_t i = 0; i < _shape[0]; ++i) {
        float res_i = 0;
        for (std::size_t j = 0; j < _shape[1]; ++j) {
          res_i += (operator()(i, j) * (*other)(j));
        }
        res.push_back(res_i);
      }

      // grad
      if (_requires_grad || other->requires_grad()) {
        std::shared_ptr<Tensor> self = shared_from_this();
        std::vector<std::shared_ptr<Tensor>> parents{self, other};
        std::function<void(const std::vector<float> &)> grad_fn =
            [self, other](const std::vector<float> &grad_output) {
              std::vector<float> grad_self;
              std::vector<float> grad_other;

              for (std::size_t i = 0; i < self->shape()[0]; ++i) {
                for (std::size_t j = 0; j < self->shape()[1]; ++j) {
                  grad_self.push_back((*other)(j) * grad_output[i]);
                }
              }

              for (std::size_t j = 0; j < other->shape()[0]; ++j) {
                float grad_other_j = 0;
                for (std::size_t i = 0; i < self->shape()[0]; ++i) {
                  grad_other_j += ((*self)(i, j) * grad_output[i]);
                }
                grad_other.push_back(grad_other_j);
              }

              self->add_to_grad(grad_self);
              other->add_to_grad(grad_other);
            };

        return std::make_shared<Tensor>(res, grad_fn, parents, true);
      }
      return std::make_shared<Tensor>(res);
    }

    // 1D x 2D
    if (_shape.size() == 1 && other->shape().size() == 2) {
      std::vector<float> res;
      for (std::size_t j = 0; j < other->shape()[1]; ++j) {
        float res_j = 0;
        for (std::size_t i = 0; i < other->shape()[0]; ++i) {
          res_j += (operator()(i) * (*other)(i, j));
        }
        res.push_back(res_j);
      }

      // grad
      if (_requires_grad || other->requires_grad()) {
        std::shared_ptr<Tensor> self = shared_from_this();
        std::vector<std::shared_ptr<Tensor>> parents{self, other};
        std::function<void(const std::vector<float> &)> grad_fn =
            [self, other](const std::vector<float> &grad_output) {
              std::vector<float> grad_self;
              std::vector<float> grad_other;

              for (std::size_t i = 0; i < self->shape()[0]; ++i) {
                float grad_self_i = 0;
                for (std::size_t j = 0; j < other->shape()[1]; ++j) {
                  grad_self_i += ((*other)(i, j) * grad_output[j]);
                }
                grad_self.push_back(grad_self_i);
              }

              for (std::size_t i = 0; i < other->shape()[0]; ++i) {
                for (std::size_t j = 0; j < other->shape()[1]; ++j) {
                  grad_other.push_back((*self)(i)*grad_output[j]);
                }
              }

              self->add_to_grad(grad_self);
              other->add_to_grad(grad_other);
            };

        return std::make_shared<Tensor>(res, grad_fn, parents, true);
      }

      return std::make_shared<Tensor>(res);
    }

    return std::make_shared<Tensor>(0);
  }

  // UTILITIES ============================================

  std::shared_ptr<Tensor> relu() {
    // 1D
    std::vector<float> res;
    for (std::size_t i = 0; i < _shape[0]; ++i) {
      float val = operator()(i);
      res.push_back(val > 0 ? val : 0);
    }

    // grad
    if (_requires_grad) {
      std::shared_ptr<Tensor> self = shared_from_this();
      std::vector<std::shared_ptr<Tensor>> parents{self};
      std::function<void(const std::vector<float> &)> grad_fn =
          [self](const std::vector<float> &grad_output) {
            std::vector<float> grad_self;
            for (std::size_t i = 0; i < self->shape()[0]; ++i) {
              float grad_i = (*self)(i) > 0 ? 1 : 0;
              grad_self.push_back(grad_output[i] * grad_i);
            }
            self->add_to_grad(grad_self);
          };

      return std::make_shared<Tensor>(res, grad_fn, parents, true);
    }
    return std::make_shared<Tensor>(res);
  }

  std::shared_ptr<Tensor> log() {
    if (_shape.size() != 1) {
      throw std::runtime_error("log only supports 1D Tensor for now");
    }

    std::vector<float> res;
    for (std::size_t i = 0; i < _shape[0]; ++i) {
      float value = operator()(i);
      if (value <= 0.0f) {
        throw std::runtime_error("Input must be positive");
      }
      res.push_back(std::log(value));
    }

    // grad
    if (_requires_grad) {
      std::shared_ptr<Tensor> self = shared_from_this();
      std::vector<std::shared_ptr<Tensor>> parents{self};
      std::function<void(const std::vector<float> &)> grad_fn =
          [self](const std::vector<float> &grad_output) {
            std::vector<float> grad_self;
            for (std::size_t i = 0; i < self->shape()[0]; ++i) {
              grad_self.push_back(grad_output[i] * (1.0f / (*self)(i)));
            }
            self->add_to_grad(grad_self);
          };

      return std::make_shared<Tensor>(res, grad_fn, parents, true);
    }
    return std::make_shared<Tensor>(res);
  }

  std::shared_ptr<Tensor> neg() {
    // 0D (scalar)
    if (_shape.size() == 0) {
      float res = -1 * item();
      if (_requires_grad) {
        std::shared_ptr<Tensor> self = shared_from_this();
        std::vector<std::shared_ptr<Tensor>> parents{self};
        std::function<void(const std::vector<float> &)> grad_fn =
            [self](const std::vector<float> &grad_output) {
              self->add_to_grad({-1 * grad_output[0]});
            };
        return std::make_shared<Tensor>(res, grad_fn, parents, true);
      }
      return std::make_shared<Tensor>(res);
    }

    if (_shape.size() != 1) {
      throw std::runtime_error("Neg only supports 1D Tensor for now");
    }

    std::vector<float> res;
    for (std::size_t i = 0; i < _shape[0]; ++i) {
      res.push_back(-1 * operator()(i));
    }

    // grad
    if (_requires_grad) {
      std::shared_ptr<Tensor> self = shared_from_this();
      std::vector<std::shared_ptr<Tensor>> parents{self};
      std::function<void(const std::vector<float> &)> grad_fn =
          [self](const std::vector<float> &grad_output) {
            std::vector<float> grad_self;
            for (std::size_t i = 0; i < self->shape()[0]; ++i) {
              grad_self.push_back(-1 * grad_output[i]);
            }
            self->add_to_grad(grad_self);
          };

      return std::make_shared<Tensor>(res, grad_fn, parents, true);
    }
    return std::make_shared<Tensor>(res);
  }

  std::shared_ptr<Tensor> softmax() {
    // suppose vector v -> [v0, v1, v2, ..., vn]
    // softmax_i = e_i - max(v) / [sum(e^(j - max(v))) for j in v]
    if (_shape.size() != 1) {
      throw std::runtime_error("Softmax only supports 1D Tensor for now");
    }

    float max_val = operator()(0);
    for (std::size_t i = 0; i < _shape[0]; ++i) {
      max_val = std::max(max_val, operator()(i));
    }

    std::vector<float> exp_vals;
    float sum_exp = 0;
    for (std::size_t i = 0; i < _shape[0]; ++i) {
      float exp_val = std::exp(operator()(i) - max_val);
      exp_vals.push_back(exp_val);
      sum_exp += exp_val;
    }

    std::vector<float> res;
    for (std::size_t i = 0; i < _shape[0]; ++i) {
      res.push_back(exp_vals[i] / sum_exp);
    }

    // grad
    if (_requires_grad) {
      std::shared_ptr<Tensor> self = shared_from_this();
      std::vector<std::shared_ptr<Tensor>> parents{self};
      std::function<void(const std::vector<float> &)> grad_fn =
          [self, exp_vals, sum_exp](const std::vector<float> &grad_output) {
            std::vector<float> grad_self;
            float sum_exp_squared = std::pow(sum_exp, 2);
            for (std::size_t i = 0; i < exp_vals.size(); ++i) {
              float grad_i = 0;
              for (std::size_t k = 0; k < exp_vals.size(); ++k) {
                float grad_k = 0;
                if (i == k) {
                  grad_k =
                      ((exp_vals[i] * sum_exp) - (std::pow(exp_vals[i], 2))) /
                      sum_exp_squared;
                } else {
                  grad_k = (-1 * exp_vals[k] * exp_vals[i]) / sum_exp_squared;
                }

                grad_i += grad_output[k] * grad_k;
              }
              grad_self.push_back(grad_i);
            }
            self->add_to_grad(grad_self);
          };

      return std::make_shared<Tensor>(res, grad_fn, parents, true);
    }
    return std::make_shared<Tensor>(res);
  }
};