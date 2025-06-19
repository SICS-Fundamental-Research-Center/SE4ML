clean_ml:
	@echo "Cleaning up saved ML models..."
	rm -rf src/AutogluonModels

clean_eval:
	@echo "Cleaning up ML models for evaluation..."
	rm -rf src/AutogluonModels/*/eval

clean_llm:
	@echo "Cleaning up LLM cache..."
	rm -rf data/*/llm_cache

clean_gen:
	@echo "Cleaning up intermediate results for the generation phase..."
	rm -rf data/*/generation

clean_sel:
	@echo "Cleaning up intermediate results for the selection phase..."
	rm -rf data/*/selection

clean_openfe:
	@echo "Cleaning up OpenFE cache..."
	rm -rf openfe_tmp_data.feather

clean_autofeat:
	@echo "Cleaning up AutoFeat cache..."
	rm -rf saved_weights
	rm -rf AutogluonModels

clean: clean_ml clean_llm clean_gen clean_sel clean_openfe clean_autofeat
	@echo "Cleaned up all generated files."
	rm -rf src/*/__pycache__
	

.PHONY: clean_ml clean_llm clean_gen clean_sel clean_openfe clean_autofeat clean
