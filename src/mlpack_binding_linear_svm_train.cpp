#define BINDING_TYPE BINDING_TYPE_DUCKDB
#include "mlpack/methods/linear_svm/linear_svm_train_main.cpp"
#include "mlpack_binding_linear_svm_train.hpp"

namespace duckdb {

void MlpackBindingLinearSvmTrainTableFunction(ClientContext &context, TableFunctionInput &data_p, DataChunk &output) {
  // documented in the duckdb mlpack extension examples
  bool silent = get_setting<bool>(context, "mlpack_silent");

  auto &resdata = const_cast<MlpackModelData &>(data_p.bind_data->Cast<MlpackModelData>());

  // if we have been called, return nothing
  if (resdata.data_returned) {
    output.SetChildCardinality(0);
    return;
  }

  // Access parameters from corresponding table
  std::map<std::string, std::string> params = get_parameters(context, resdata.parameters);

  // Create an empty parameters object that we will fill...
  mlpack::util::Params p(mlpack::IO::Parameters("linear_svm_train"));
  // Create an empty timers object we'll pass to the binding.
  mlpack::util::Timers t;

  // matrix, required: training
  // Explanatory variables i.e. 'training'
  arma::mat dataset = get_armadillo_matrix_transposed<double>(context, resdata.features);
  p.Get<arma::mat>("training") = dataset;
  p.SetPassed("training");

  // standard option: delta
  if (params.count("delta") > 0) {
     p.Get<double>("delta") = std::stod(params["delta"]);
     p.SetPassed("delta");
  }
  // standard option: epochs
  if (params.count("epochs") > 0) {
     p.Get<int>("epochs") = std::stoi(params["epochs"]);
     p.SetPassed("epochs");
  }
  // Row<size_t>, required: labels
  // Dependent variable i.e. 'labels'
  // double here because of macos arm64 linker for duckdb.
  arma::Row<double> vecdbl = get_armadillo_row<double>(context, resdata.labels);
  arma::Row<size_t> vec = arma::conv_to<arma::Row<size_t>>::from(vecdbl);
  if (arma::min(vec) != 0)
    vec = vec - 1;
  p.Get<arma::Row<size_t>>("labels") = vec;
  p.SetPassed("labels");

  // standard option: lambda
  if (params.count("lambda") > 0) {
     p.Get<double>("lambda") = std::stod(params["lambda"]);
     p.SetPassed("lambda");
  }
  // standard option: max_iterations
  if (params.count("max_iterations") > 0) {
     p.Get<int>("max_iterations") = std::stoi(params["max_iterations"]);
     p.SetPassed("max_iterations");
  }
  // standard option: no_intercept
  if (params.count("no_intercept") > 0) {
     p.Get<bool>("no_intercept") = (params["no_intercept"] == "true" ? true : false);
     p.SetPassed("no_intercept");
  }
  // standard option: num_classes
  if (params.count("num_classes") > 0) {
     p.Get<int>("num_classes") = std::stoi(params["num_classes"]);
     p.SetPassed("num_classes");
  }
  // standard option: optimizer
  if (params.count("optimizer") > 0) {
     p.Get<std::string>("optimizer") = (params["optimizer"]);
     p.SetPassed("optimizer");
  }
  // standard option: seed
  if (params.count("seed") > 0) {
     p.Get<int>("seed") = std::stoi(params["seed"]);
     p.SetPassed("seed");
  }
  // standard option: shuffle
  if (params.count("shuffle") > 0) {
     p.Get<bool>("shuffle") = (params["shuffle"] == "true" ? true : false);
     p.SetPassed("shuffle");
  }
  // standard option: step_size
  if (params.count("step_size") > 0) {
     p.Get<double>("step_size") = std::stod(params["step_size"]);
     p.SetPassed("step_size");
  }
  // standard option: tolerance
  if (params.count("tolerance") > 0) {
     p.Get<double>("tolerance") = std::stod(params["tolerance"]);
     p.SetPassed("tolerance");
  }
  // standard option: verbose
  if (params.count("verbose") > 0) {
     p.Get<bool>("verbose") = (params["verbose"] == "true" ? true : false);
     p.SetPassed("verbose");
  }

  // Now call the binding.
  linear_svm_train(p, t);

  // output_model
  auto model = p.Get<mlpack::LinearSVMModel*>("output_model");
  std::string sermod = SerializeObject<mlpack::LinearSVMModel>(*model);
  output.SetChildCardinality(1);
  output.data[0].SetValue(0, "model");
  output.data[1].SetValue(0, sermod);
  resdata.data_returned = true; // mark that we have been called
}

} // namespace duckdb
