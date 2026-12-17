#define BINDING_TYPE BINDING_TYPE_DUCKDB
#include "mlpack/methods/random_forest/random_forest_probabilities_main.cpp"
#include "mlpack_random_forest.hpp"

namespace duckdb {

void MlpackBindingRandomForestProbabilitiesTableFunction(ClientContext &context, TableFunctionInput &data_p, DataChunk &output) {
  bool verbose = get_setting<bool>(context, "mlpack_verbose");
  bool silent = get_setting<bool>(context, "mlpack_silent");

  auto &resdata = const_cast<MlpackModelData &>(data_p.bind_data->Cast<MlpackModelData>());

  // if we have been called, return nothing
  if (resdata.data_returned) {
    output.SetChildCardinality(0);
    return;
  }

  // Create an empty parameters object that we will fill...
  mlpack::util::Params p(mlpack::IO::Parameters("random_forest_probabilities"));
  // Create an empty timers object we'll pass to the binding.
  mlpack::util::Timers t;

  // Explanatory variables i.e. 'features'
  arma::mat dataset = get_armadillo_matrix_transposed<double>(context, resdata.features);
  p.Get<arma::mat>("test") = dataset;
  p.SetPassed("test");

  std::string jsonmodel = retrieve_model(context, resdata.model);
  mlpack::RandomForestModel model;
  UnserializeObject<mlpack::RandomForestModel>(jsonmodel, model);
  p.Get<mlpack::RandomForestModel*>("input_model") = &model;
  p.SetPassed("input_model");

  // Now call the binding.
  random_forest_probabilities(p, t);

  arma::mat prob = p.Get<arma::mat>("probabilities");
  idx_t n = prob.n_cols;
  output.SetChildCardinality(n);
  for (idx_t i = 0; i < n; i++) {
    output.data[0].SetValue(i, prob.col(i).max());
  }
  resdata.data_returned = true; // mark that we have been called
}

} // namespace duckdb
