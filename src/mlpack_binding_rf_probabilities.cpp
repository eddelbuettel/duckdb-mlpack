#define BINDING_TYPE BINDING_TYPE_DUCKDB
#include "mlpack/methods/random_forest/random_forest_probabilities_main.cpp"
#include "mlpack_random_forest.hpp"

namespace duckdb {

void MlpackBindingRandomForestProbabilitiesTableFunction(ClientContext &context, TableFunctionInput &data_p,
                                                         DataChunk &output) {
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
	mlpack::util::Params p(mlpack::IO::Parameters("random_forest_probabilities"));
	// Create an empty timers object we'll pass to the binding.
	mlpack::util::Timers t;

	// input_model
	std::string jsonmodel = retrieve_model(context, resdata.model);
	mlpack::RandomForestModel model;
	UnserializeObject<mlpack::RandomForestModel>(jsonmodel, model);
	p.Get<mlpack::RandomForestModel *>("input_model") = &model;
	p.SetPassed("input_model");

	// matrix, required: test
	// Explanatory variables i.e. 'test'
	arma::mat dataset = get_armadillo_matrix_transposed<double>(context, resdata.features);
	p.Get<arma::mat>("test") = dataset;
	p.SetPassed("test");

#if 0
  // Row<size_t>, required: test_labels
  // Dependent variable i.e. 'test_labels'
  // double here because of macos arm64 linker for duckdb.
  arma::Row<double> vecdbl = get_armadillo_row<double>(context, resdata.labels);
  arma::Row<size_t> vec = arma::conv_to<arma::Row<size_t>>::from(vecdbl);
  if (arma::min(vec) != 0)
    vec = vec - 1;
  p.Get<arma::Row<size_t>>("test_labels") = vec;
  p.SetPassed("test_labels");
#endif

	// standard option: verbose
	if (params.count("verbose") > 0) {
		p.Get<bool>("verbose") = (params["verbose"] == "true" ? true : false);
		p.SetPassed("verbose");
	}

	// Now call the binding.
	random_forest_probabilities(p, t);

	// arma mat: probabilities
	arma::mat prob = p.Get<arma::mat>("probabilities");
	idx_t n = prob.n_cols;
	output.SetChildCardinality(n);
	for (idx_t i = 0; i < n; i++) {
		output.data[0].SetValue(i, prob.col(i).max());
	}
	resdata.data_returned = true; // mark that we have been called
}

} // namespace duckdb
