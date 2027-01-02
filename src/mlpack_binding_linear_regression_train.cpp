#define BINDING_TYPE BINDING_TYPE_DUCKDB
#include "mlpack/methods/linear_regression/linear_regression_train_main.cpp"
#include "mlpack_binding_linear_regression_train.hpp"

namespace duckdb {

void MlpackBindingLinearRegressionTrainTableFunction(ClientContext &context, TableFunctionInput &data_p,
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
	mlpack::util::Params p(mlpack::IO::Parameters("linear_regression_train"));
	// Create an empty timers object we'll pass to the binding.
	mlpack::util::Timers t;

	// matrix, required: training
	// Explanatory variables i.e. 'training'
	arma::mat dataset = get_armadillo_matrix_transposed<double>(context, resdata.features);
	p.Get<arma::mat>("training") = dataset;
	p.SetPassed("training");

	// standard option: lambda
	if (params.count("lambda") > 0) {
		p.Get<double>("lambda") = std::stod(params["lambda"]);
		p.SetPassed("lambda");
	}
	// rowvec, required: training_responses
	// Dependent variable i.e. 'training_responses'
	arma::rowvec vec = get_armadillo_row<double>(context, resdata.labels);
	p.Get<arma::rowvec>("training_responses") = vec;
	p.SetPassed("training_responses");

	// standard option: verbose
	if (params.count("verbose") > 0) {
		p.Get<bool>("verbose") = (params["verbose"] == "true" ? true : false);
		p.SetPassed("verbose");
	}

	// Now call the binding.
	linear_regression_train(p, t);

	// output_model
	auto model = p.Get<mlpack::LinearRegression<> *>("output_model");
	std::string sermod = SerializeObject<mlpack::LinearRegression<>>(*model);
	output.SetChildCardinality(1);
	output.data[0].SetValue(0, "model");
	output.data[1].SetValue(0, sermod);
	resdata.data_returned = true; // mark that we have been called
}

} // namespace duckdb
