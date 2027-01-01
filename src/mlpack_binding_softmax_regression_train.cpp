#define BINDING_TYPE BINDING_TYPE_DUCKDB
#include "mlpack/methods/softmax_regression/softmax_regression_train_main.cpp"
#include "mlpack_binding_softmax_regression_train.hpp"

namespace duckdb {

void MlpackBindingSoftmaxRegressionTrainTableFunction(ClientContext &context, TableFunctionInput &data_p, DataChunk &output) {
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
  mlpack::util::Params p(mlpack::IO::Parameters("softmax_regression_train"));
  // Create an empty timers object we'll pass to the binding.
  mlpack::util::Timers t;

  // Row<size_t>, required: labels
  // Dependent variable i.e. 'labels'
  // double here because of macos arm64 linker for duckdb.
  arma::Row<double> vecdbl = get_armadillo_row<double>(context, resdata.labels);
  arma::Row<size_t> vec = arma::conv_to<arma::Row<size_t>>::from(vecdbl);
  if (arma::min(vec) != 0)
    vec = vec - 1;
  p.Get<arma::Row<size_t>>("labels") = vec;
  p.SetPassed("labels");

  // matrix, required: training
  // Explanatory variables i.e. 'training'
  arma::mat dataset = get_armadillo_matrix_transposed<double>(context, resdata.features);
  p.Get<arma::mat>("training") = dataset;
  p.SetPassed("training");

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
  // standard option: number_of_classes
  if (params.count("number_of_classes") > 0) {
     p.Get<int>("number_of_classes") = std::stoi(params["number_of_classes"]);
     p.SetPassed("number_of_classes");
  }
  // standard option: verbose
  if (params.count("verbose") > 0) {
     p.Get<bool>("verbose") = (params["verbose"] == "true" ? true : false);
     p.SetPassed("verbose");
  }

  // Now call the binding.
  softmax_regression_train(p, t);

  // output_model
  auto model = p.Get<mlpack::SoftmaxRegression<>*>("output_model");
  std::string sermod = SerializeObject<mlpack::SoftmaxRegression<>>(*model);
  output.SetChildCardinality(1);
  output.data[0].SetValue(0, "model");
  output.data[1].SetValue(0, sermod);
  resdata.data_returned = true; // mark that we have been called
}

} // namespace duckdb
