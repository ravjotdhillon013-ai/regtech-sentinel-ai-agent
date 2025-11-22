from ai_agent_framework import AgentManager, LLMTool, ExcelParserTool, MemoryBank, SessionService, Logger

# Initialize core services
memory_bank = MemoryBank()
session_service = SessionService()
logger = Logger()

# Define custom tools
excel_parser = ExcelParserTool(file_format='xlsx')
anomaly_detector = CustomAnomalyDetectionTool()

# Agent 1: Log Extraction Agent (sequential)
class LogExtractionAgent:
    def __init__(self, parser, memory, logger):
        self.parser = parser
        self.memory = memory
        self.logger = logger

    def run(self, input_file):
        self.logger.info("Starting log extraction")
        data = self.parser.parse(input_file)
        self.memory.save('raw_logs', data)
        self.logger.info(f"Extracted {len(data)} incidents")
        return data

# Agent 2: Analysis Agent powered by LLM (parallel)
class AnalysisAgent:
    def __init__(self, llm_tool, memory, logger):
        self.llm = llm_tool
        self.memory = memory
        self.logger = logger

    def run(self):
        raw_logs = self.memory.get('raw_logs')
        summaries = []
        for incident in raw_logs:
            summary = self.llm.summarize_incident(incident['description'])
            summaries.append(summary)
        self.memory.save('summaries', summaries)
        self.logger.info(f"Generated {len(summaries)} summaries")
        return summaries

# Agent 3: Anomaly Detection Agent (parallel)
class AnomalyDetectionAgent:
    def __init__(self, anomaly_tool, memory, logger):
        self.anomaly_tool = anomaly_tool
        self.memory = memory
        self.logger = logger

    def run(self):
        raw_logs = self.memory.get('raw_logs')
        anomalies = self.anomaly_tool.detect(raw_logs)
        self.memory.save('anomalies', anomalies)
        self.logger.info(f"Detected {len(anomalies)} anomalies")
        return anomalies

# Orchestrator to manage agents
def main(input_file):
    manager = AgentManager(session_service, memory_bank, logger)

    # Sequentially extract logs
    extract_agent = LogExtractionAgent(excel_parser, memory_bank, logger)
    raw_data = extract_agent.run(input_file)

    # Parallel analysis
    analysis_agent = AnalysisAgent(LLMTool(), memory_bank, logger)
    anomaly_agent = AnomalyDetectionAgent(anomaly_detector, memory_bank, logger)

    results = manager.run_parallel([analysis_agent, anomaly_agent])

    # Final report generation
    manager.generate_report(results)
    logger.info("Project run complete")

if __name__ == '__main__':
    main('financial_cyber_incidents_log.xlsx')
