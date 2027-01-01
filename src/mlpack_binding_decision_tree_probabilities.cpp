#define BINDING_TYPE BINDING_TYPE_DUCKDB
#include "mlpack/methods/decision_tree/decision_tree_probabilities_main.cpp"
#include "mlpack_binding_decision_tree_probabilities.hpp"

namespace duckdb {

void MlpackBindingDecisionTreeProbabilitiesTableFunction(ClientContext &context, TableFunctionInput &data_p,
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
	mlpack::util::Params p(mlpack::IO::Parameters("decision_tree_probabilities"));
	// Create an empty timers object we'll pass to the binding.
	mlpack::util::Timers t;

	// input_model
	std::string jsonmodel = retrieve_model(context, resdata.model);
	mlpack::DecisionTreeModel model;
	UnserializeObject<mlpack::DecisionTreeModel>(jsonmodel, model);
	p.Get<mlpack::DecisionTreeModel *>("input_model") = &model;
	p.SetPassed("input_model");

	// matrix with info, required :test
	// Explanatory variables i.e. 'test'
	arma::mat m = get_armadillo_matrix_transposed<double>(context, resdata.features);
	DatasetInfo d(m.n_rows);
	std::tuple<DatasetInfo, arma::mat> dm {d, m};
	p.Get<std::tuple<DatasetInfo, arma::mat>>("test") = dm;
	p.SetPassed("test");

	// standard option: verbose
	if (params.count("verbose") > 0) {
		p.Get<bool>("verbose") = (params["verbose"] == "true" ? true : false);
		p.SetPassed("verbose");
	}

	// Now call the binding.
	decision_tree_probabilities(p, t);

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
