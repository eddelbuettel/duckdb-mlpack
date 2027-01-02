#define BINDING_TYPE BINDING_TYPE_DUCKDB
#include "mlpack/methods/bayesian_linear_regression/bayesian_linear_regression_predict_main.cpp"
#include "mlpack_binding_bayesian_linear_regression_predict.hpp"

namespace duckdb {

void MlpackBindingBayesianLinearRegressionPredictTableFunction(ClientContext &context, TableFunctionInput &data_p,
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
	mlpack::util::Params p(mlpack::IO::Parameters("bayesian_linear_regression_predict"));
	// Create an empty timers object we'll pass to the binding.
	mlpack::util::Timers t;

	// input_model
	std::string jsonmodel = retrieve_model(context, resdata.model);
	mlpack::BayesianLinearRegression<> model;
	UnserializeObject<mlpack::BayesianLinearRegression<>>(jsonmodel, model);
	p.Get<mlpack::BayesianLinearRegression<> *>("input_model") = &model;
	p.SetPassed("input_model");

	// matrix, required: test
	// Explanatory variables i.e. 'test'
	arma::mat dataset = get_armadillo_matrix_transposed<double>(context, resdata.features);
	p.Get<arma::mat>("test") = dataset;
	p.SetPassed("test");

	// standard option: stddevs
	if (params.count("stddevs") > 0) {
		p.Get<bool>("stddevs") = (params["stddevs"] == "true" ? true : false);
		p.SetPassed("stddevs");
	}
	// standard option: verbose
	if (params.count("verbose") > 0) {
		p.Get<bool>("verbose") = (params["verbose"] == "true" ? true : false);
		p.SetPassed("verbose");
	}

	// Now call the binding.
	bayesian_linear_regression_predict(p, t);

	// arma mat: predictions
	arma::mat prob = p.Get<arma::mat>("predictions");
	idx_t n = prob.n_cols;
	output.SetChildCardinality(n);
	for (idx_t i = 0; i < n; i++) {
		output.data[0].SetValue(i, prob.col(i).max());
	}
	resdata.data_returned = true; // mark that we have been called
}

} // namespace duckdb
