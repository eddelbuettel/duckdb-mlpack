#define BINDING_TYPE BINDING_TYPE_DUCKDB
#include "mlpack/methods/adaboost/adaboost_train_main.cpp"
#include "mlpack_binding_adaboost_train.hpp"

namespace duckdb {

void MlpackBindingAdaboostTrainTableFunction(ClientContext &context, TableFunctionInput &data_p, DataChunk &output) {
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
  mlpack::util::Params p(mlpack::IO::Parameters("adaboost_train"));
  // Create an empty timers object we'll pass to the binding.
  mlpack::util::Timers t;

  // matrix, required: training
  // Explanatory variables i.e. 'training'
  arma::mat dataset = get_armadillo_matrix_transposed<double>(context, resdata.features);
  p.Get<arma::mat>("training") = dataset;
  p.SetPassed("training");

  // standard option: iterations
  if (params.count("iterations") > 0) {
     p.Get<int>("iterations") = std::stoi(params["iterations"]);
     p.SetPassed("iterations");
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
  // standard option: weak_learner
  if (params.count("weak_learner") > 0) {
     p.Get<std::string>("weak_learner") = (params["weak_learner"]);
     p.SetPassed("weak_learner");
  }

  // Now call the binding.
  adaboost_train(p, t);

  // output_model
  auto model = p.Get<mlpack::AdaBoostModel*>("output_model");
  std::string sermod = SerializeObject<mlpack::AdaBoostModel>(*model);
  output.SetChildCardinality(1);
  output.data[0].SetValue(0, "model");
  output.data[1].SetValue(0, sermod);
  resdata.data_returned = true; // mark that we have been called
}

} // namespace duckdb
