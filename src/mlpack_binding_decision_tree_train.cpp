#define BINDING_TYPE BINDING_TYPE_DUCKDB
#include "mlpack/methods/decision_tree/decision_tree_train_main.cpp"
#include "mlpack_binding_decision_tree_train.hpp"

namespace duckdb {

void MlpackBindingDecisionTreeTrainTableFunction(ClientContext &context, TableFunctionInput &data_p, DataChunk &output) {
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
  mlpack::util::Params p(mlpack::IO::Parameters("decision_tree_train"));
  // Create an empty timers object we'll pass to the binding.
  mlpack::util::Timers t;

  // matrix with info, required :training
  // Explanatory variables i.e. 'training'
  arma::mat m = get_armadillo_matrix_transposed<double>(context, resdata.features);
  DatasetInfo d(m.n_rows);
  std::tuple<DatasetInfo, arma::mat> dm{d, m};
  p.Get<std::tuple<DatasetInfo, arma::mat>>("training") = dm;
  p.SetPassed("training");

  // Row<size_t>, required: labels
  // Dependent variable i.e. 'labels'
  // double here because of macos arm64 linker for duckdb.
  arma::Row<double> vecdbl = get_armadillo_row<double>(context, resdata.labels);
  arma::Row<size_t> vec = arma::conv_to<arma::Row<size_t>>::from(vecdbl);
  if (arma::min(vec) != 0)
    vec = vec - 1;
  p.Get<arma::Row<size_t>>("labels") = vec;
  p.SetPassed("labels");

  // standard option: maximum_depth
  if (params.count("maximum_depth") > 0) {
     p.Get<int>("maximum_depth") = std::stoi(params["maximum_depth"]);
     p.SetPassed("maximum_depth");
  }
  // standard option: minimum_gain_split
  if (params.count("minimum_gain_split") > 0) {
     p.Get<double>("minimum_gain_split") = std::stod(params["minimum_gain_split"]);
     p.SetPassed("minimum_gain_split");
  }
  // standard option: minimum_leaf_size
  if (params.count("minimum_leaf_size") > 0) {
     p.Get<int>("minimum_leaf_size") = std::stoi(params["minimum_leaf_size"]);
     p.SetPassed("minimum_leaf_size");
  }
  // standard option: print_training_accuracy
  if (params.count("print_training_accuracy") > 0) {
     p.Get<bool>("print_training_accuracy") = (params["print_training_accuracy"] == "true" ? true : false);
     p.SetPassed("print_training_accuracy");
  }
  // standard option: verbose
  if (params.count("verbose") > 0) {
     p.Get<bool>("verbose") = (params["verbose"] == "true" ? true : false);
     p.SetPassed("verbose");
  }

  // Now call the binding.
  decision_tree_train(p, t);

  // output_model
  auto model = p.Get<mlpack::DecisionTreeModel*>("output_model");
  std::string sermod = SerializeObject<mlpack::DecisionTreeModel>(*model);
  output.SetChildCardinality(1);
  output.data[0].SetValue(0, "model");
  output.data[1].SetValue(0, sermod);
  resdata.data_returned = true; // mark that we have been called
}

} // namespace duckdb
