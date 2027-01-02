
#include <mlpack/core/util/version.hpp>
#include <armadillo_bits/arma_version.hpp>

#include "mlpack_model_data.hpp"
#include "mlpack_utilities.hpp"

namespace duckdb {

// Standard 'train' function interface for classification receiving 'feature, labels, params, model' and
// returning (integer) classifications along with model (as JSON string) in model table
unique_ptr<FunctionData> MlpackTrainTableBindInt(ClientContext &context, TableFunctionBindInput &input,
                                                 vector<LogicalType> &return_types, vector<Identifier> &names) {
	auto resdata = make_uniq<MlpackModelData>();
	resdata->features = input.inputs[0].GetValue<std::string>();
	resdata->labels = input.inputs[1].GetValue<std::string>();
	resdata->parameters = input.inputs[2].GetValue<std::string>();
	resdata->model = input.inputs[3].GetValue<std::string>();
	names = {"predicted"};
	return_types = {LogicalType::INTEGER};
	resdata->return_types = return_types;
	resdata->names = names;
	return std::move(resdata);
}

// Standard 'train' function interface for regression receiving 'feature, labels, params, model' and
// returning (double) fitted values along with model (as JSON string) in model table
unique_ptr<FunctionData> MlpackTrainTableBindDouble(ClientContext &context, TableFunctionBindInput &input,
                                                    vector<LogicalType> &return_types, vector<Identifier> &names) {
	auto resdata = make_uniq<MlpackModelData>();
	resdata->features = input.inputs[0].GetValue<std::string>();
	resdata->labels = input.inputs[1].GetValue<std::string>();
	resdata->parameters = input.inputs[2].GetValue<std::string>();
	resdata->model = input.inputs[3].GetValue<std::string>();
	names = {"predicted"};
	return_types = {LogicalType::DOUBLE};
	resdata->return_types = return_types;
	resdata->names = names;
	return std::move(resdata);
}

// Binding 'train' function interface for regression receiving 'feature, labels, params' and
// returning model as JSON string in two-column (previous format, '<key, json>') model table
unique_ptr<FunctionData> MlpackBindingTrainTableBindVarchar(ClientContext &context, TableFunctionBindInput &input,
                                                            vector<LogicalType> &return_types,
                                                            vector<Identifier> &names) {
	auto resdata = make_uniq<MlpackModelData>();
	resdata->features = input.inputs[0].GetValue<std::string>();
	resdata->labels = input.inputs[1].GetValue<std::string>();
	resdata->parameters = input.inputs[2].GetValue<std::string>();
	names = {"key", "json"};
	return_types = {LogicalType::VARCHAR, LogicalType::VARCHAR};
	resdata->return_types = return_types;
	resdata->names = names;
	return std::move(resdata);
}

// Standard 'train' function interface for unsupervides classification receiving 'feature, params, model'
// and returning (integer) classifications along with model (as JSON string) in model table
unique_ptr<FunctionData> MlpackUnsupervisedTrainTableBindInt(ClientContext &context, TableFunctionBindInput &input,
                                                             vector<LogicalType> &return_types,
                                                             vector<Identifier> &names) {
	auto resdata = make_uniq<MlpackModelData>();
	resdata->features = input.inputs[0].GetValue<std::string>();
	resdata->parameters = input.inputs[1].GetValue<std::string>();
	resdata->model = input.inputs[2].GetValue<std::string>();
	names = {"predicted"};
	return_types = {LogicalType::INTEGER};
	resdata->return_types = return_types;
	resdata->names = names;
	return std::move(resdata);
}

// Standard 'predict' function receiving 'features, model' and returning integer classifications
unique_ptr<FunctionData> MlpackPredictTableBindInt(ClientContext &context, TableFunctionBindInput &input,
                                                   vector<LogicalType> &return_types, vector<Identifier> &names) {
	auto resdata = make_uniq<MlpackModelData>();
	resdata->features = input.inputs[0].GetValue<std::string>();
	resdata->model = input.inputs[1].GetValue<std::string>();
	names = {"predicted"};
	return_types = {LogicalType::INTEGER};
	resdata->return_types = return_types;
	resdata->names = names;
	return std::move(resdata);
}
// Binding 'predict' function receiving 'model, features, parameters' and returning integer classifications
unique_ptr<FunctionData> MlpackBindingPredictTableBindInt(ClientContext &context, TableFunctionBindInput &input,
                                                          vector<LogicalType> &return_types,
                                                          vector<Identifier> &names) {
	auto resdata = make_uniq<MlpackModelData>();
	resdata->model = input.inputs[0].GetValue<std::string>();
	resdata->features = input.inputs[1].GetValue<std::string>();
	resdata->parameters = input.inputs[2].GetValue<std::string>();
	names = {"predicted"};
	return_types = {LogicalType::INTEGER};
	resdata->return_types = return_types;
	resdata->names = names;
	return std::move(resdata);
}
// Binding 'predict' function receiving 'model, features, parameters' and returning double probabilities (or fits)
unique_ptr<FunctionData> MlpackBindingPredictTableBindDouble(ClientContext &context, TableFunctionBindInput &input,
                                                             vector<LogicalType> &return_types,
                                                             vector<Identifier> &names) {
	auto resdata = make_uniq<MlpackModelData>();
	resdata->model = input.inputs[0].GetValue<std::string>();
	resdata->features = input.inputs[1].GetValue<std::string>();
	resdata->parameters = input.inputs[2].GetValue<std::string>();
	names = {"predicted"};
	return_types = {LogicalType::DOUBLE};
	resdata->return_types = return_types;
	resdata->names = names;
	return std::move(resdata);
}

// Standard 'probabilities' (or fitted values) function receiving 'features, model' and returning
// double values
unique_ptr<FunctionData> MlpackPredictTableBindDouble(ClientContext &context, TableFunctionBindInput &input,
                                                      vector<LogicalType> &return_types, vector<Identifier> &names) {
	auto resdata = make_uniq<MlpackModelData>();
	resdata->features = input.inputs[0].GetValue<std::string>();
	resdata->model = input.inputs[1].GetValue<std::string>();
	names = {"predicted"};
	return_types = {LogicalType::DOUBLE};
	resdata->return_types = return_types;
	resdata->names = names;
	return std::move(resdata);
}

void MlpackMlpackVersion(DataChunk &args, ExpressionState &state, Vector &result) {
	// there are no argument-less UDFs, or at least I found no easy way to register one
	// so we fake a one-element argument vector and the Excecute() make one call where
	// our constant payload is returned
	Vector ignored_vector(LogicalType::VARCHAR, 1, VectorDataInitialization::UNINITIALIZED);
	UnaryExecutor::Execute<string_t, string_t>(ignored_vector, result, 1, [&](string_t unused) {
		return StringVector::AddString(result, mlpack::util::GetVersion());
	});
}
void MlpackArmadilloVersion(DataChunk &args, ExpressionState &state, Vector &result) {
	Vector ignored_vector(LogicalType::VARCHAR, 1, VectorDataInitialization::UNINITIALIZED);
	UnaryExecutor::Execute<string_t, string_t>(ignored_vector, result, 1, [&](string_t unused) {
		return StringVector::AddString(result, arma_version::as_string());
	});
}

} // namespace duckdb
