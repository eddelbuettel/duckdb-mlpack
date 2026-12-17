#define BINDING_TYPE BINDING_TYPE_DUCKDB
#include "mlpack/methods/random_forest/random_forest_train_main.cpp"
#include "mlpack_random_forest.hpp"

namespace duckdb {

void MlpackBindingRandomForestTrainTableFunction(ClientContext &context, TableFunctionInput &data_p, DataChunk &output) {
  bool verbose = get_setting<bool>(context, "mlpack_verbose");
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
  mlpack::util::Params p(mlpack::IO::Parameters("random_forest_train"));
  // Create an empty timers object we'll pass to the binding.
  mlpack::util::Timers t;

  // Explanatory variables i.e. 'features'
  arma::mat dataset = get_armadillo_matrix_transposed<double>(context, resdata.features);

  p.Get<arma::mat>("training") = dataset;
  p.SetPassed("training");

  // Dependent variable i.e. 'labels'
  arma::Row<double> labelsvecdbl = get_armadillo_row<double>(context, resdata.labels);
  arma::Row<size_t> labelsvec = arma::conv_to<arma::Row<size_t>>::from(labelsvecdbl);
  if (arma::min(labelsvec) != 0)
    labelsvec = labelsvec - 1;

  p.Get<arma::Row<size_t>>("labels") = labelsvec;
  p.SetPassed("labels");

  if (params.count("maximum_depth") > 0) {
    p.Get<int>("maximum_depth") = std::stoi(params["maximum_depth"]);
    p.SetPassed("maximum_depth");
  }
  if (params.count("minimum_gain_split") > 0) {
    p.Get<double>("minimum_gain_split") = std::stod(params["minimum_gain_split"]);
    p.SetPassed("minimum_gain_split");
  }
  if (params.count("minimum_leaf_size") > 0) {
    p.Get<int>("minimum_leaf_size") = std::stoi(params["minimum_leaf_size"]);
    p.SetPassed("minimum_leaf_size");
  }
  if (params.count("num_trees") > 0) {
    p.Get<int>("num_trees") = std::stoi(params["num_trees"]);
    p.SetPassed("num_trees");
  }
  if (params.count("print_training_accuracy") > 0) {
    p.Get<bool>("print_training_accuracy") = (params["print_training_accuracy"] == "true" ? true : false );
    p.SetPassed("print_training_accuracy");
  }
  if (params.count("seed") > 0) {
    p.Get<int>("seed") = std::stoi(params["seed"]);
    p.SetPassed("seed");
  }
  if (params.count("subspace_dim") > 0) {
    p.Get<int>("subspace_dim") = std::stoi(params["subspace_dim"]);
    p.SetPassed("subspace_dim");
  }
  // Now call the binding.
  random_forest_train(p, t);

  // Extract the model
  auto model = p.Get<mlpack::RandomForestModel*>("output_model");
  std::string sermod = SerializeObject<mlpack::RandomForestModel>(*model);
  store_model(context, resdata.model, sermod);

  resdata.data_returned = true; // mark that we have been called
}

} // namespace duckdb
