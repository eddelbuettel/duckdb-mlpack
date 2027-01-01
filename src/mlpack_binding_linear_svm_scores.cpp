#define BINDING_TYPE BINDING_TYPE_DUCKDB
#include "mlpack/methods/linear_svm/linear_svm_scores_main.cpp"
#include "mlpack_binding_linear_svm_scores.hpp"

namespace duckdb {

void MlpackBindingLinearSvmScoresTableFunction(ClientContext &context, TableFunctionInput &data_p, DataChunk &output) {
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
  mlpack::util::Params p(mlpack::IO::Parameters("linear_svm_scores"));
  // Create an empty timers object we'll pass to the binding.
  mlpack::util::Timers t;

  // input_model
  std::string jsonmodel = retrieve_model(context, resdata.model);
  mlpack::LinearSVMModel model;
  UnserializeObject<mlpack::LinearSVMModel>(jsonmodel, model);
  p.Get<mlpack::LinearSVMModel*>("input_model") = &model;
  p.SetPassed("input_model");

  // matrix, required: test
  // Explanatory variables i.e. 'test'
  arma::mat dataset = get_armadillo_matrix_transposed<double>(context, resdata.features);
  p.Get<arma::mat>("test") = dataset;
  p.SetPassed("test");

  // standard option: verbose
  if (params.count("verbose") > 0) {
     p.Get<bool>("verbose") = (params["verbose"] == "true" ? true : false);
     p.SetPassed("verbose");
  }

  // Now call the binding.
  linear_svm_scores(p, t);

  // arma mat: scores
  arma::mat prob = p.Get<arma::mat>("scores");
  idx_t n = prob.n_cols;
  output.SetChildCardinality(n);
  for (idx_t i = 0; i < n; i++) {
    output.data[0].SetValue(i, prob.col(i).max());
  }
  resdata.data_returned = true; // mark that we have been called
}

} // namespace duckdb
