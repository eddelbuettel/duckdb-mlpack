#define BINDING_TYPE BINDING_TYPE_DUCKDB
#include "mlpack/methods/lars/lars_train_main.cpp"
#include "mlpack_binding_lars_train.hpp"

namespace duckdb {

void MlpackBindingLarsTrainTableFunction(ClientContext &context, TableFunctionInput &data_p, DataChunk &output) {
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
  mlpack::util::Params p(mlpack::IO::Parameters("lars_train"));
  // Create an empty timers object we'll pass to the binding.
  mlpack::util::Timers t;

  // matrix, required: input
  // Explanatory variables i.e. 'input'
  arma::mat dataset = get_armadillo_matrix<double>(context, resdata.features);
  p.Get<arma::mat>("input") = dataset;
  p.SetPassed("input");

  // rowvec, required: responses
  // Dependent variable i.e. 'responses'
  arma::rowvec vec = get_armadillo_row<double>(context, resdata.labels);
  p.Get<arma::rowvec>("responses") = vec;
  p.SetPassed("responses");

  // standard option: lambda1
  if (params.count("lambda1") > 0) {
     p.Get<double>("lambda1") = std::stod(params["lambda1"]);
     p.SetPassed("lambda1");
  }
  // standard option: lambda2
  if (params.count("lambda2") > 0) {
     p.Get<double>("lambda2") = std::stod(params["lambda2"]);
     p.SetPassed("lambda2");
  }
  // standard option: no_intercept
  if (params.count("no_intercept") > 0) {
     p.Get<bool>("no_intercept") = (params["no_intercept"] == "true" ? true : false);
     p.SetPassed("no_intercept");
  }
  // standard option: no_normalize
  if (params.count("no_normalize") > 0) {
     p.Get<bool>("no_normalize") = (params["no_normalize"] == "true" ? true : false);
     p.SetPassed("no_normalize");
  }
  // standard option: use_cholesky
  if (params.count("use_cholesky") > 0) {
     p.Get<bool>("use_cholesky") = (params["use_cholesky"] == "true" ? true : false);
     p.SetPassed("use_cholesky");
  }
  // standard option: verbose
  if (params.count("verbose") > 0) {
     p.Get<bool>("verbose") = (params["verbose"] == "true" ? true : false);
     p.SetPassed("verbose");
  }

  // Now call the binding.
  lars_train(p, t);

  // output_model
  auto model = p.Get<mlpack::LARS<>*>("output_model");
  std::string sermod = SerializeObject<mlpack::LARS<>>(*model);
  output.SetChildCardinality(1);
  output.data[0].SetValue(0, "model");
  output.data[1].SetValue(0, sermod);
  resdata.data_returned = true; // mark that we have been called
}

} // namespace duckdb
