#include "classes/tensor.cpp"
#include "data/mnist.cpp"
#include "utils/utils.cpp"
#include <cstddef>
#include <iostream>
#include <memory>
#include <vector>

int main() {
  std::string data_dir =
      (std::filesystem::path(MLP_CPP_SOURCE_DIR) / "data" / "mnist").string();

  download_mnist_if_needed(data_dir);
  std::vector<MNISTSample> train_data =
      load_mnist(data_dir + "/train-images-idx3-ubyte",
                 data_dir + "/train-labels-idx1-ubyte");

  // Configs
  float min_float = -0.05f;
  float max_float = 0.05f;
  float lr = 0.0005;
  float batch_size = 32;
  std::size_t epochs = 10;
  int num_classes = 10;

  // Weight Initialization ===========================
  // W1 = [764, 512]
  // b1 = [512]
  std::shared_ptr<Tensor> w_1 = Tensor::create(
      init_random_matrix(28 * 28, 512, min_float, max_float), true);
  std::shared_ptr<Tensor> b_1 =
      Tensor::create(init_random_vector(512, min_float, max_float), true);

  // W2 = [512, 128]
  // b2 = [128]
  std::shared_ptr<Tensor> w_2 =
      Tensor::create(init_random_matrix(512, 128, min_float, max_float), true);
  std::shared_ptr<Tensor> b_2 =
      Tensor::create(init_random_vector(128, min_float, max_float), true);

  // W3 = [128, 10]
  // b3 = [10]
  std::shared_ptr<Tensor> w_3 =
      Tensor::create(init_random_matrix(128, 10, min_float, max_float), true);
  std::shared_ptr<Tensor> b_3 =
      Tensor::create(init_random_vector(10, min_float, max_float), true);

  std::vector<std::shared_ptr<Tensor>> params{w_1, b_1, w_2, b_2, w_3, b_3};

  // Training Loop ====================================
  for (std::size_t epoch = 0; epoch < epochs; ++epoch) {
    float cur_batch_count = 0;
    float epoch_loss = 0;
    int epoch_correct = 0;
    std::size_t step_count = 0;
    std::cout << "\nEpoch " << epoch + 1 << "/" << epochs << '\n';

    for (std::size_t train_idx = 0; train_idx < train_data.size();
         ++train_idx) {

      cur_batch_count++;
      std::shared_ptr<Tensor> input_x =
          Tensor::create(train_data[train_idx].image, false);

      // Forward Pass
      std::shared_ptr<Tensor> h1 = *input_x * w_1;
      std::shared_ptr<Tensor> h1_b = *h1 + b_1;
      std::shared_ptr<Tensor> h1_relu = h1_b->relu();

      std::shared_ptr<Tensor> h2 = *h1_relu * w_2;
      std::shared_ptr<Tensor> h2_b = *h2 + b_2;
      std::shared_ptr<Tensor> h2_relu = h2_b->relu();

      std::shared_ptr<Tensor> h3 = *h2_relu * w_3;
      std::shared_ptr<Tensor> h3_b = *h3 + b_3;
      std::shared_ptr<Tensor> logits = h3_b->relu();

      std::vector<float> target_vector(num_classes, 0.0f);
      target_vector[train_data[train_idx].label] = 1.0f; // One hot encoding
      std::shared_ptr<Tensor> target =
          Tensor::create(target_vector, false); // Create tensor

      std::shared_ptr<Tensor> probs = logits->softmax();

      // Accuracy calculation
      float max_prob = -1.0f;
      int predicted_label = -1;
      for (int i = 0; i < num_classes; ++i) {
        float p = (*probs)(i);
        if (p > max_prob) {
          max_prob = p;
          predicted_label = i;
        }
      }
      if (predicted_label == train_data[train_idx].label) {
        epoch_correct++;
      }

      std::shared_ptr<Tensor> log_probs = probs->log();
      std::shared_ptr<Tensor> dot_log_probs = *log_probs * target;
      std::shared_ptr<Tensor> loss = dot_log_probs->neg();

      epoch_loss += loss->item();

      // Backward Pass
      loss->backward();

      if (cur_batch_count == batch_size) {
        for (std::size_t i = 0; i < params.size(); ++i) {
          params[i]->sgd_step(lr, cur_batch_count);
          params[i]->zero_grad();
        }

        step_count++;
        if (step_count % 100 == 0) {
          std::cout << "Step: " << step_count
                    << " | Loss: " << epoch_loss / (step_count * batch_size)
                    << " | Acc: "
                    << (float)epoch_correct / (step_count * batch_size) * 100.0f
                    << "%\n";
        }
        cur_batch_count = 0;
      }
    }
    if (cur_batch_count > 0) {
      for (std::size_t i = 0; i < params.size(); ++i) {
        params[i]->sgd_step(lr, cur_batch_count);
        params[i]->zero_grad();
      }
      step_count++;
      cur_batch_count = 0;
    }

    std::cout << "Epoch " << epoch + 1
              << " Summary | Loss: " << epoch_loss / train_data.size()
              << " | Acc: " << (float)epoch_correct / train_data.size() * 100.0f
              << "%\n";
  }
}