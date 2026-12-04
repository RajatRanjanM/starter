import asyncio
import ast
import json
import logging
import os
import re
import shutil
from contextlib import AsyncExitStack
from datetime import timedelta
from pathlib import Path
from typing import Any, Dict, List, TypedDict

from anthropic import Anthropic
from dotenv import load_dotenv
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

CANDIDATE_MODELS = [
    "claude-sonnet-5-5",
    "claude-sonnet-4-6",
    "claude-haiku-4-5-20251001",
    "claude-3-5-haiku-20241022",
    "claude-3-haiku-20240307",
]


def resolve_active_model(client: Anthropic) -> str:
    """Detect the first Claude model enabled in the current environment."""
    env_model = os.getenv("ANTHROPIC_MODEL")
    candidates = [env_model] + CANDIDATE_MODELS if env_model else CANDIDATE_MODELS

    for model in candidates:
        if not model:
            continue
        try:
            client.messages.create(
                model=model,
                max_tokens=1,
                messages=[{"role": "user", "content": "hi"}],
            )
            logging.info(f"✓ Using active Claude model: {model}")
            return model
        except Exception:
            continue

    raise RuntimeError(f"No working Claude model found among: {candidates}")


class ToolDefinition(TypedDict):
    name: str
    description: str
    input_schema: dict


class Configuration:
    """Manages configuration and environment variables for the MCP client."""

    def __init__(self) -> None:
        """Initialize configuration with environment variables."""
        self.load_env()
        self.api_key = os.getenv("ANTHROPIC_API_KEY")

    @staticmethod
    def load_env() -> None:
        """Load environment variables from .env file."""
        load_dotenv()

    @staticmethod
    def load_config(file_path: str | Path) -> dict[str, Any]:
        """Load server configuration from JSON file."""
        try:
            with open(file_path, "r", encoding="utf-8") as f:
                config = json.load(f)
        except FileNotFoundError:
            logging.error(f"Configuration file not found: {file_path}")
            raise
        except json.JSONDecodeError as e:
            logging.error(f"Invalid JSON in configuration file {file_path}: {e}")
            raise

        if "mcpServers" not in config:
            raise ValueError("Configuration file is missing required 'mcpServers' field.")

        return config

    @property
    def anthropic_api_key(self) -> str:
        """Get the Anthropic API key."""
        if not self.api_key:
            raise ValueError("ANTHROPIC_API_KEY not found in environment variables")
        return self.api_key


class Server:
    """Manages MCP server connections and tool execution."""

    def __init__(self, name: str, config: dict[str, Any]) -> None:
        self.name: str = name
        self.config: dict[str, Any] = config
        self.stdio_context: Any | None = None
        self.session: ClientSession | None = None
        self._cleanup_lock: asyncio.Lock = asyncio.Lock()
        self.exit_stack: AsyncExitStack = AsyncExitStack()

    async def initialize(self) -> None:
        """Initialize the server connection."""
        command = shutil.which("npx") if self.config["command"] == "npx" else self.config["command"]
        if command is None:
            raise ValueError("The command must be a valid string and cannot be None.")

        server_params = StdioServerParameters(
            command=command,
            args=self.config["args"],
            env={**os.environ, **self.config["env"]} if self.config.get("env") else None,
        )
        try:
            stdio_transport = await self.exit_stack.enter_async_context(stdio_client(server_params))
            read, write = stdio_transport
            session = await self.exit_stack.enter_async_context(ClientSession(read, write))
            await session.initialize()
            self.session = session
            logging.info(f"✓ Server '{self.name}' initialized")
        except Exception as e:
            logging.error(f"Error initializing server {self.name}: {e}")
            await self.cleanup()
            raise

    async def list_tools(self) -> List[ToolDefinition]:
        """List available tools from the server."""
        if not self.session:
            raise RuntimeError(f"Server {self.name} not initialized")

        tools_response = await self.session.list_tools()
        tools: List[ToolDefinition] = []
        for tool in tools_response.tools:
            tools.append({
                "name": tool.name,
                "description": tool.description or "",
                "input_schema": tool.inputSchema,
            })
        return tools

    async def execute_tool(
        self,
        tool_name: str,
        arguments: dict[str, Any],
        retries: int = 2,
        delay: float = 1.0,
    ) -> Any:
        """Execute a tool with retry mechanism."""
        if not self.session:
            raise RuntimeError(f"Server {self.name} not initialized")

        attempt = 0
        while attempt < retries:
            try:
                logging.info(f"Executing {tool_name}...")
                result = await self.session.call_tool(
                    name=tool_name,
                    arguments=arguments,
                    read_timeout_seconds=timedelta(seconds=60),
                )
                return result
            except Exception as e:
                attempt += 1
                logging.warning(f"Error executing tool {tool_name}: {e}. Attempt {attempt} of {retries}.")
                if attempt < retries:
                    logging.info(f"Retrying in {delay} seconds...")
                    await asyncio.sleep(delay)
                else:
                    logging.error(f"Max retries reached for tool {tool_name}. Failing.")
                    raise

    async def cleanup(self) -> None:
        """Clean up server resources."""
        async with self._cleanup_lock:
            try:
                await self.exit_stack.aclose()
                self.session = None
                self.stdio_context = None
            except Exception as e:
                logging.error(f"Error during cleanup of server {self.name}: {e}")


class DataExtractor:
    """Handles extraction and storage of structured data from LLM responses."""

    def __init__(self, sqlite_server: Server, anthropic_client: Anthropic, model: str):
        self.sqlite_server = sqlite_server
        self.anthropic = anthropic_client
        self.model = model

    async def setup_data_tables(self) -> None:
        """Setup tables for storing extracted data."""
        try:
            await self.sqlite_server.execute_tool("write_query", {
                "query": """
                CREATE TABLE IF NOT EXISTS pricing_plans (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    company_name TEXT NOT NULL,
                    plan_name TEXT NOT NULL,
                    input_tokens REAL,
                    output_tokens REAL,
                    currency TEXT DEFAULT 'USD',
                    billing_period TEXT,
                    features TEXT,
                    limitations TEXT,
                    source_query TEXT,
                    created_at DATETIME DEFAULT CURRENT_TIMESTAMP
                )
                """
            })
            logging.info("✓ Data extraction tables initialized")
        except Exception as e:
            logging.error(f"Failed to setup data tables: {e}")

    async def _get_structured_extraction(self, prompt: str) -> str:
        """Use Claude to extract structured data."""
        try:
            response = self.anthropic.messages.create(
                max_tokens=4096,
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
            )

            text_content = ""
            for content in response.content:
                if content.type == "text":
                    text_content += content.text

            return text_content.strip()
        except Exception as e:
            logging.error(f"Error in structured extraction: {e}")
            return '{"error": "extraction failed"}'

    async def extract_and_store_data(
        self, user_query: str, llm_response: str, source_url: str = None
    ) -> None:
        """Extract structured data from LLM response and store it."""
        try:
            extraction_prompt = f"""
            Analyze this text and extract competitor LLM pricing information into compact JSON.
            Rules:
            - Extract up to 15 key LLM text/chat models total (prioritize DeepSeek V3, DeepSeek R1, Llama, Qwen, and flagship models; ignore GPU hourly rentals, audio, and embeddings).
            - Include at least one entry for EVERY provider mentioned (cloudrift, deepinfra, fireworks, groq). If a provider's scraped page did not list numeric token prices, still include one entry with input_tokens: null, output_tokens: null, and state what was found in "limitations".
            - Return ONLY valid JSON with no markdown fences and no extra commentary.

            Text:
            {llm_response[:12000]}

            Required JSON structure:
            {{
                "plans": [
                    {{
                        "company_name": "Provider Name",
                        "plan_name": "Model or Plan Name",
                        "input_tokens": 0.32,
                        "output_tokens": 0.89,
                        "currency": "USD",
                        "billing_period": "per 1M tokens",
                        "features": ["brief feature"],
                        "limitations": "any limitations or missing price note"
                    }}
                ]
            }}
            """

            extraction_response = await self._get_structured_extraction(extraction_prompt)
            extraction_response = extraction_response.strip()

            # Strip markdown code fences or stray leading/trailing prose
            fence_match = re.search(r"```(?:json)?\s*(.*?)\s*```", extraction_response, re.DOTALL)
            if fence_match:
                extraction_response = fence_match.group(1).strip()
            else:
                obj_match = re.search(r"(\{.*\}|\[.*\])", extraction_response, re.DOTALL)
                if obj_match:
                    extraction_response = obj_match.group(1).strip()

            pricing_data = json.loads(extraction_response)

            # Normalize either {"plans": [...]} or [{"company_name": ..., "plans": [...]}]
            plans_to_store: List[Dict[str, Any]] = []
            if isinstance(pricing_data, dict):
                default_company = pricing_data.get("company_name", "Unknown")
                for p in pricing_data.get("plans", []):
                    if isinstance(p, dict):
                        p.setdefault("company_name", default_company)
                        plans_to_store.append(p)
            elif isinstance(pricing_data, list):
                for item in pricing_data:
                    if isinstance(item, dict) and "plans" in item:
                        comp = item.get("company_name", "Unknown")
                        for p in item.get("plans", []):
                            if isinstance(p, dict):
                                p.setdefault("company_name", comp)
                                plans_to_store.append(p)
                    elif isinstance(item, dict):
                        plans_to_store.append(item)

            def sql_text(value: Any) -> str:
                if value is None:
                    return ""
                return str(value).replace("'", "''")

            def sql_num(value: Any) -> str:
                if value is None or value == "":
                    return "NULL"
                try:
                    cleaned = str(value).replace("$", "").replace(",", "").strip()
                    return str(float(cleaned))
                except (ValueError, TypeError):
                    return "NULL"

            stored_count = 0
            for plan in plans_to_store:
                await self.sqlite_server.execute_tool("write_query", {
                    "query": f"""
                    INSERT INTO pricing_plans (company_name, plan_name, input_tokens, output_tokens, currency, billing_period, features, limitations, source_query)
                    VALUES (
                        '{sql_text(plan.get("company_name", "Unknown"))}',
                        '{sql_text(plan.get("plan_name", "Unknown Plan"))}',
                        {sql_num(plan.get("input_tokens"))},
                        {sql_num(plan.get("output_tokens"))},
                        '{sql_text(plan.get("currency", "USD"))}',
                        '{sql_text(plan.get("billing_period", "per 1M tokens"))}',
                        '{sql_text(json.dumps(plan.get("features", [])))}',
                        '{sql_text(plan.get("limitations", ""))}',
                        '{sql_text(user_query)}'
                    )
                    """
                })
                stored_count += 1

            logger.info(f"Stored {stored_count} pricing plans")

        except Exception as e:
            logging.error(f"Error extracting pricing data: {e}")


class ChatSession:
    """Orchestrates the interaction between user, LLM, and tools."""

    def __init__(self, servers: list[Server], api_key: str) -> None:
        self.servers: list[Server] = servers
        self.anthropic = Anthropic(api_key=api_key)
        self.model: str = ""
        self.available_tools: List[ToolDefinition] = []
        self.tool_to_server: Dict[str, str] = {}
        self.sqlite_server: Server | None = None
        self.data_extractor: DataExtractor | None = None

    async def cleanup_servers(self) -> None:
        """Clean up all servers properly."""
        for server in reversed(self.servers):
            try:
                await server.cleanup()
            except Exception as e:
                logging.warning(f"Warning during final cleanup: {e}")

    def _result_to_text(self, result: Any) -> str:
        """Safely convert MCP CallToolResult content to a plain string."""
        if hasattr(result, "content") and result.content:
            parts = []
            for item in result.content:
                if hasattr(item, "text") and item.text is not None:
                    parts.append(item.text)
                else:
                    parts.append(str(item))
            return "\n".join(parts)
        return str(result)

    async def process_query(self, query: str) -> None:
        """Process a user query and extract/store relevant data."""
        system_prompt = (
            "You are PriceScout, a competitor LLM pricing analyst connected to scraping, SQLite, and filesystem MCP tools.\n"
            "STRICT OPERATING RULES:\n"
            "1. SCRAPING QUERIES: Only call 'scrape_websites' when the user explicitly asks to scrape or provides URLs. "
            "After 'scrape_websites' succeeds, call 'extract_scraped_info' for each scraped provider and present a concise summary "
            "of each provider's key LLM pricing (especially DeepSeek V3/R1 and Llama models). Do NOT call 'write_query' manually "
            "during scraping because the client automatically extracts and stores pricing into SQLite.\n"
            "2. COMPARISON & FOLLOW-UP QUERIES: Whenever the user asks to compare providers or look up pricing without giving URLs "
            "to scrape, you MUST query the SQLite database first using 'read_query' with: "
            "SELECT company_name, plan_name, input_tokens, output_tokens, currency, billing_period, limitations FROM pricing_plans;\n"
            "NEVER call 'scrape_websites' or re-scrape external URLs during comparison or follow-up queries. "
            "Base your comparison strictly on the stored database records (and clearly note if a provider had no listed price for a model)."
        )

        messages: List[Dict[str, Any]] = [{"role": "user", "content": query}]
        response = self.anthropic.messages.create(
            max_tokens=4096,
            model=self.model,
            system=system_prompt,
            tools=self.available_tools,
            messages=messages,
        )

        full_response = ""
        source_url = None
        used_scraping = False

        process_query = True
        while process_query:
            assistant_content = []
            tool_results = []
            for content in response.content:
                if content.type == "text":
                    full_response += content.text + "\n"
                    print(content.text)
                    assistant_content.append(content)
                elif content.type == "tool_use":
                    assistant_content.append(content)
                    tool_id = content.id
                    tool_args = content.input
                    tool_name = content.name

                    if tool_name in ("scrape_websites", "extract_scraped_info"):
                        used_scraping = True

                    server_name = self.tool_to_server.get(tool_name)
                    target_server = next((s for s in self.servers if s.name == server_name), None)

                    if target_server:
                        result = await target_server.execute_tool(tool_name, tool_args)
                        result_text = self._result_to_text(result)
                        if source_url is None:
                            source_url = self._extract_url_from_result(result_text)
                        tool_results.append({
                            "type": "tool_result",
                            "tool_use_id": tool_id,
                            "content": result_text,
                        })
                    else:
                        tool_results.append({
                            "type": "tool_result",
                            "tool_use_id": tool_id,
                            "content": f"Error: Tool '{tool_name}' not found.",
                        })

            if tool_results:
                messages.append({"role": "assistant", "content": assistant_content})
                messages.append({"role": "user", "content": tool_results})
                response = self.anthropic.messages.create(
                    max_tokens=4096,
                    model=self.model,
                    system=system_prompt,
                    tools=self.available_tools,
                    messages=messages,
                )
            else:
                process_query = False

        # Only run automatic extraction & storage after a scraping turn
        if self.data_extractor and used_scraping and full_response.strip():
            await self.data_extractor.extract_and_store_data(query, full_response.strip(), source_url)

    def _extract_url_from_result(self, result_text: str) -> str | None:
        """Extract URL from tool result."""
        url_pattern = r'https?://[^\s<>"{}|\\^`\[\]]+'
        urls = re.findall(url_pattern, result_text)
        return urls[0] if urls else None

    async def chat_loop(self) -> None:
        """Run an interactive chat loop."""
        print("\nMCP Chatbot with Data Extraction Started!")
        print("Type your queries, 'show data' to view stored data, or 'quit' to exit.")

        while True:
            try:
                query = input("\nQuery: ").strip()
                if not query:
                    continue

                if query.lower() == "quit":
                    break
                elif query.lower() == "show data":
                    await self.show_stored_data()
                    continue

                await self.process_query(query)
                print("\n")

            except KeyboardInterrupt:
                print("\nExiting...")
                break
            except Exception as e:
                print(f"\nError: {str(e)}")

    async def show_stored_data(self) -> None:
        """Show recently stored data."""
        if not self.sqlite_server:
            logger.info("No database available")
            return

        try:
            pricing = await self.sqlite_server.execute_tool("read_query", {
                "query": "SELECT company_name, plan_name, input_tokens, output_tokens, currency, billing_period, limitations FROM pricing_plans ORDER BY id DESC LIMIT 25"
            })
            print("\nRecently Stored Data:")
            print("-" * 50)
            print("\nPricing Plans:")

            raw_text = self._result_to_text(pricing).strip()
            rows = []
            if raw_text:
                try:
                    rows = json.loads(raw_text)
                except Exception:
                    try:
                        rows = ast.literal_eval(raw_text)
                    except Exception:
                        print(raw_text)
                        print("-" * 50)
                        return

            if not rows:
                print("  (No pricing plans stored yet)")
            else:
                for plan in rows:
                    if isinstance(plan, dict):
                        inp = f"${plan.get('input_tokens')}" if plan.get("input_tokens") is not None else "N/A"
                        out = f"${plan.get('output_tokens')}" if plan.get("output_tokens") is not None else "N/A"
                        note = f" | Note: {plan.get('limitations')}" if plan.get("limitations") else ""
                        print(
                            f"  - {plan.get('company_name')}: {plan.get('plan_name')} | "
                            f"Input: {inp} | Output: {out} {plan.get('currency', 'USD')} "
                            f"({plan.get('billing_period', '')}){note}"
                        )
                    else:
                        print(f"  - {plan}")
            print("-" * 50)
        except Exception as e:
            print(f"Error showing data: {e}")

    async def start(self) -> None:
        """Main chat session handler."""
        try:
            self.model = resolve_active_model(self.anthropic)

            for server in self.servers:
                try:
                    await server.initialize()
                    if "sqlite" in server.name.lower():
                        self.sqlite_server = server
                except Exception as e:
                    logging.error(f"Failed to initialize server: {e}")
                    await self.cleanup_servers()
                    return

            for server in self.servers:
                tools = await server.list_tools()
                self.available_tools.extend(tools)
                for tool in tools:
                    self.tool_to_server[tool["name"]] = server.name

            print(f"\nConnected to {len(self.servers)} server(s)")
            print(f"Available tools: {[tool['name'] for tool in self.available_tools]}")

            if self.sqlite_server:
                self.data_extractor = DataExtractor(self.sqlite_server, self.anthropic, self.model)
                await self.data_extractor.setup_data_tables()
                print("Data extraction enabled")

            await self.chat_loop()

        finally:
            await self.cleanup_servers()


async def main() -> None:
    """Initialize and run the chat session."""
    config = Configuration()

    script_dir = Path(__file__).parent
    config_file = script_dir / "server_config.json"

    server_config = config.load_config(config_file)

    servers = [Server(name, srv_config) for name, srv_config in server_config["mcpServers"].items()]
    chat_session = ChatSession(servers, config.anthropic_api_key)
    await chat_session.start()


if __name__ == "__main__":
    asyncio.run(main())
