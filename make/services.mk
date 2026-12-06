##@ Service Management

.PHONY: down restart up vllm-up

up: ## Start the inference service (vllm-gpu)
	@echo "$(CYAN)Starting the inference service...$(RESET)"
	docker compose -f $(INFER_COMPOSE) up -d
	@echo "$(GREEN)Service started. Use 'make status' to check health.$(RESET)"

down: ## Stop the inference service
	@echo "$(CYAN)Stopping the inference service...$(RESET)"
	docker compose -f $(INFER_COMPOSE) down
	@echo "$(GREEN)Service stopped.$(RESET)"

restart: ## Restart the inference service
	@echo "$(CYAN)Restarting the inference service...$(RESET)"
	docker compose -f $(INFER_COMPOSE) restart
	@echo "$(GREEN)Service restarted.$(RESET)"

# Named for the service so the organism judge and teacher steps read as what
# they start; it is the same service `up` starts.
vllm-up: ## Start vllm-gpu (the teacher and judge service)
	@echo "$(CYAN)Starting vllm-gpu...$(RESET)"
	docker compose -f $(INFER_COMPOSE) up -d vllm-gpu
	@echo "$(GREEN)vllm-gpu started on port 8003.$(RESET)"
