#define BINDING_TYPE BINDING_TYPE_DUCKDB
#include "mlpack/methods/bayesian_linear_regression/bayesian_linear_regression_train_main.cpp"
#include "mlpack_binding_bayesian_linear_regression_train.hpp"

namespace duckdb {

void MlpackBindingBayesianLinearRegressionTrainTableFunction(ClientContext &context, TableFunctionInput &data_p, DataChunk &output) {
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
  mlpack::util::Params p(mlpack::IO::Parameters("bayesian_linear_regression_train"));
  // Create an empty timers object we'll pass to the binding.
  mlpack::util::Timers t;

  // matrix, required: input
  // Explanatory variables i.e. 'input'
  arma::mat dataset = get_armadillo_matrix_transposed<double>(context, resdata.features);
  p.Get<arma::mat>("input") = dataset;
  p.SetPassed("input");

  // rowvec, required: responses
  // Dependent variable i.e. 'responses'
  arma::rowvec vec = get_armadillo_row<double>(context, resdata.labels);
  p.Get<arma::rowvec>("responses") = vec;
  p.SetPassed("responses");

  // standard option: center
  if (params.count("center") > 0) {
     p.Get<bool>("center") = (params["center"] == "true" ? true : false);
     p.SetPassed("center");
  }
  // standard option: scale
  if (params.count("scale") > 0) {
     p.Get<bool>("scale") = (params["scale"] == "true" ? true : false);
     p.SetPassed("scale");
  }
  // standard option: verbose
  if (params.count("verbose") > 0) {
     p.Get<bool>("verbose") = (params["verbose"] == "true" ? true : false);
     p.SetPassed("verbose");
  }

  // Now call the binding.
  bayesian_linear_regression_train(p, t);

  // output_model
  auto model = p.Get<mlpack::BayesianLinearRegression<>*>("output_model");
  std::string sermod = SerializeObject<mlpack::BayesianLinearRegression<>>(*model);
  output.SetChildCardinality(1);
  output.data[0].SetValue(0, "model");
  output.data[1].SetValue(0, sermod);
  resdata.data_returned = true; // mark that we have been called
}

} // namespace duckdb
