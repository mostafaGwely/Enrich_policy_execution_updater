import asyncio
import logging
from datetime import datetime, timedelta
from typing import Dict, List, Optional
from dataclasses import dataclass
from enum import Enum
import json
from pathlib import Path
from elasticsearch import AsyncElasticsearch, NotFoundError
import os
import sys
from math import floor
import inspect
from logging.handlers import RotatingFileHandler

class Config:
    """System configuration"""
    POLICY_DISCOVERY_INTERVAL = 60  # Interval (seconds) to check for new enrich policies in Elasticsearch
    SOURCE_CHECK_INTERVAL = 30  # Interval (seconds) to check source indices for changes
    MIN_EXECUTION_INTERVAL = 300  # Minimum interval (seconds) between executions of the same policy
    MAX_CONCURRENT_EXECUTIONS = 5  # Maximum number of concurrent policy executions
    EXECUTION_TIMEOUT = 3600  # Maximum execution time (seconds) for a policy
    MAX_RETRIES = 3  # Maximum number of retries for failed executions
    RETRY_DELAY = 60  # Delay (seconds) between retries

    INGESTION_STABLE_MAX_CHECKS = 10  # Maximum checks before ignoring index for ingestion stability
    INGESTION_CHECK_WINDOW = 10  # Interval (seconds) to check for ingestions
    INGESTION_STABLE_CHECKS = 3  # Number of consecutive checks with no ingestion before triggering execution
    INGESTION_ENFORCE_WINDOW = 60*60  # Time window (seconds) to enforce execution if index was updated

    EXECUTION_CHECK_WINDOW = 10  # Interval (seconds) to check execution status for completion

    MAX_INGESTION_WAIT = 21600  # Maximum wait time (seconds) for ingestion (6 hours)
    MAX_CONCURRENT_MONITOR_WORKERS = 100  # Maximum number of concurrent monitor workers
    MAX_CONCURRENT_EXECUTION_WORKERS = 1  # Maximum number of concurrent execution workers

    ES_SCHEME = os.getenv("ES_SCHEME", "https")  # Elasticsearch connection scheme (http/https)
    ES_HOST = os.getenv("ES_HOST", "localhost")  # Elasticsearch host address
    ES_PORT = int(os.getenv("ES_PORT", "9200"))  # Elasticsearch port
    ES_API_KEY = os.getenv("ES_API_KEY", "")  # Elasticsearch API key (set via environment variable)
    ES_VERIFY_SSL = os.getenv("ES_VERIFY_SSL", "False").lower() == "true"  # Verify SSL for Elasticsearch connection

    def set_min_execution_workers(self, resp):
        logger.debug("Starting to set minimum execution workers based on Elasticsearch thread pool stats.")
        writer_threads = [0]
        search_threads = [0]
        for node_id, node_data in resp["nodes"].items():
            logger.debug(f"Evaluating node_id: {node_id}, node_data: {node_data}")
            if "data_content" in node_data.get("roles", []):
                logger.debug(f"Node {node_id} has 'data_content' role. Processing thread pool stats.")
                thread_pool = node_data.get("thread_pool", {})
                search_threads.append(thread_pool.get("search", {}).get("threads", 0))
                writer_threads.append(thread_pool.get("write", {}).get("threads", 0))
                logger.debug(f"Writer threads so far: {writer_threads}")
                logger.debug(f"Search threads so far: {search_threads}")
        recommended_workers = floor(min(sum(writer_threads), sum(search_threads)) * 0.5 ) 
        if recommended_workers < 1: 
            logger.warning(f"Recommended workers calculation resulted in less than 1. search_threads: {search_threads[1:]}, write_threads: {writer_threads[1:]}. Falling back to config default.")
            return
        self.MAX_CONCURRENT_EXECUTION_WORKERS = recommended_workers
        logger.info(f"Set recommended execution workers to {recommended_workers}.")



class RefinedLogger:
    def __init__(self, name=__name__, log_file='enrich_policy_executor.log'):
        self.logger = logging.getLogger(name)
        handler = RotatingFileHandler(log_file, maxBytes=100*1024*1024, backupCount=3)
        formatter = logging.Formatter(
            '\n%(asctime)s ===== [%(levelname)s] =====\nClass: %(class_name)s\nFunction: %(caller_func)s\nMessage: %(message)s\n=============================='
        )
        handler.setFormatter(formatter)
        self.logger.handlers = []
        self.logger.addHandler(handler)
        self.logger.setLevel(logging.INFO)


    def _get_caller_info(self):
        # Go back 3 frames: log() -> info()/debug()/etc -> user code
        frame = inspect.currentframe()
        for _ in range(3):
            if frame is not None:
                frame = frame.f_back
        class_name = ''
        func_name = ''
        if frame is not None:
            func_name = frame.f_code.co_name
            if 'self' in frame.f_locals:
                class_name = frame.f_locals['self'].__class__.__name__
        return class_name, func_name

    def log(self, level, msg):
        class_name, func_name = self._get_caller_info()
        extra = {'class_name': class_name, 'caller_func': func_name}
        self.logger.log(level, msg, extra=extra)

    def info(self, msg):
        self.log(logging.INFO, msg)

    def error(self, msg):
        self.log(logging.ERROR, msg)

    def debug(self, msg):
        self.log(logging.DEBUG, msg)

    def warning(self, msg):
        self.log(logging.WARNING, msg)

logger = RefinedLogger(__name__)


class PolicyStatus(Enum):
    """Status of an enrich policy"""
    ACTIVE = "active"
    SOURCE_DELETED = "source_deleted"
    INVALID = "invalid"
    PAUSED = "paused"


class ExecutionStatus(Enum):
    """Status of policy execution"""
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    QUEUED = "queued"


@dataclass(frozen=True)
class EnrichPolicy:
    """Represents an Elasticsearch enrich policy"""
    name: str
    indices: tuple[str, ...]
    match_field: str
    enrich_fields: tuple[str, ...]

@dataclass
class SourceIndexState:
    """State of a source index"""
    name: str
    doc_count: int = 0
    created_at: Optional[datetime] = None
    
    
@dataclass
class ExecutionRecord:
    """Record of a policy execution"""
    policy_name: str
    status: ExecutionStatus
    task_id: Optional[str] = None
    started_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None
    retry_count: int = 0
    error_message: Optional[str] = None


class ElasticSearchClient:
    def __init__(self, config: Config):
        base_url = f"{config.ES_SCHEME}://{config.ES_HOST.strip().strip('/')}:{config.ES_PORT}"
        self.es = AsyncElasticsearch(
            base_url,
            api_key=config.ES_API_KEY,
            verify_certs=config.ES_VERIFY_SSL
        )
    async def get_thread_pool(self):
        logger.debug("Fetching Elasticsearch thread pool stats.")
        try:
            resp = await self.es.nodes.stats(metric="thread_pool")
            logger.debug("Successfully fetched thread pool stats.")
            return resp
        except Exception as e:
            logger.error(f"Failed to fetch thread pool info: {e}")
            return {}
    async def get_enrich_policies(self) -> List[EnrichPolicy]:
        """Fetches enrich policies from the Elasticsearch cluster. and parse the response.
        response = {'policies': [{'config': {'match': {'name': 'profiles-company-enrich', 'indices': ['profiles'], 'match_field': 'company', 'enrich_fields': ['title', 'location', 'link', 'datePosted', 'description', 'job_application.Rating', 'job_application.Cover Letter']}}}]}
        """
        logger.debug("Fetching enrich policies from Elasticsearch.")
        try:
            response = await self.es.enrich.get_policy()
            policies = response.get('policies', [])
            logger.debug(f"Fetched {len(policies)} enrich policies from Elasticsearch.")
            parsed_policies: list[EnrichPolicy] = []
            for policy in policies:
                config = policy.get('config', {})
                type = list(config.keys())[0] if config else None
                policy_info = EnrichPolicy(
                    name=config.get(type, {}).get('name'),
                    indices=tuple(config.get(type, {}).get('indices', [])),
                    match_field=config.get(type, {}).get('match_field'),
                    enrich_fields=tuple(config.get(type, {}).get('enrich_fields', []))
                )
                # if policy_info.name == "qualys-policy-compliance-by-host-name-summary":
                #     logger.debug(f"Policy '{policy_info.name}' matches filter and will be included.")
                parsed_policies.append(policy_info)
            return parsed_policies
        except Exception as e:
            logger.error(f"Error fetching enrich policies: {e}")
            return []
        

    async def get_index_count(self, index: str) -> List[Dict[str, str]]:
        """Fetches index count from the Elasticsearch cluster.
        I'll use : _cat/indices (or _stats docs.count)
        It’s ultra-fast (milliseconds).
        It uses cached metadata from the cluster state (no Lucene traversal).
        Perfect for monitoring or polling loops.
        You only need relative change, not an exact real-time count.
        """
        logger.debug(f"Fetching document count for index '{index}'.")
        try:
            stats = await self.es.cat.indices(index=index, format="json", h=["docs.count"])
            logger.debug(f"Fetched index count for '{index}': {stats}")
            return stats
        except Exception as e:
            logger.error(f"Error fetching index count for '{index}': {e}")
            return []
    async def execute_enrich_policy(self, policy_name:str) -> Optional[str]:
        """Executes the enrich policy"""
        logger.debug(f"Starting execution of enrich policy: {policy_name}")
        try:
            task = await self.es.enrich.execute_policy(name=policy_name, wait_for_completion=False)
            logger.debug(f"Enrich policy '{policy_name}' execution started, task id: {task.get('task', None)}")
            return task.get('task', None)
        except Exception as e:
            logger.error(f"Error executing enrich policy '{policy_name}': {e}")
            return None
    async def get_task_status(self, task_id:str) -> Optional[Dict]:
        """fetches the status of a give task by its id"""
        logger.debug(f"Fetching status for task id '{task_id}'.")
        try:
            status = await self.es.tasks.get(task_id=task_id)
            logger.debug(f"Fetched status for task id '{task_id}': {status}")
            return status
        except NotFoundError: 
            logger.warning(f"Task id '{task_id}' not found in Elasticsearch.")
            return {"completed": None}
        except Exception as e:
            logger.error(f"Error fetching task status for '{task_id}': {e}")
            return None
    def __del__(self):
        try:
            loop = asyncio.get_event_loop()
            
            if loop.is_running():
                loop.create_task(self.es.close())
            else:
                loop.run_until_complete(self.es.close())
        except Exception:
            pass

class MonitorWorker:
    def __init__(self, es: ElasticSearchClient, config: Config, state_manager: 'StateManager', execution_queue: asyncio.Queue):
        self.indices: List[str] = []
        self.monitor_queue: asyncio.Queue = asyncio.Queue()
        self.running = False
        self.lock = asyncio.Lock()
        self.es_client = es
        self.config = config
        self.state_manager = state_manager
        self.execution_queue = execution_queue

    async def new_indices_to_monitor(self, indices: List[str]):
        logger.info(f"Adding new indices to monitor: {indices}")
        async with self.lock:
            self.indices.extend(indices)
            for index in indices:
                await self.monitor_queue.put(index)

    async def remove_indices_from_monitoring(self, indices: List[str]):
        logger.info(f"Removing indices from monitoring: {indices}")
        async with self.lock:
            for index in indices:
                if index in self.indices:
                    self.indices.remove(index)
                try:
                    self.monitor_queue.queue.remove(index)
                except ValueError:
                    pass

    async def run(self):
        """Main monitoring loop"""
        self.running = True
        logger.debug(f"MonitorWorker started with id: {id(self)}")
        try:
            while self.running:
                while not self.monitor_queue.empty():
                    index_name = await self.monitor_queue.get()
                    logger.debug(f"Checking index: {index_name}")
                    try:
                        await self._check_index(index_name=index_name)
                    except Exception as e:
                        logger.error(f"Error checking index '{index_name}': {e}")
                async with self.lock:
                    for index_name in self.indices:
                        await self.monitor_queue.put(index_name)
                await asyncio.sleep(20)
        except Exception as e:
            logger.error(f"MonitorWorker encountered an error: {e}")
        finally:
            logger.info(f"MonitorWorker stopped with id: {id(self)}")

    async def _check_index(self, index_name):
        """Stub: Check index for changes (API call to be implemented)"""
        logger.debug(f"Monitoring index: {index_name}")
        try:
            check = -1
            await self.state_manager.init_timeline_stats(index_name)

            while check <= self.config.INGESTION_STABLE_MAX_CHECKS and self.running:
                check +=1
                current_count = await self.es_client.get_index_count(index_name)
                if not any(current_count):
                    logger.warning(f"Could not get the count from index '{index_name}'. Skipping monitoring for this index.")
                    break
                prev_state = await self.state_manager.get_source_index_state(index_name)
    
                if not prev_state:
                    logger.info(f"First time seeing this index: {index_name}. Initializing state.")
                    new_state = SourceIndexState(
                        name=index_name,
                        doc_count=current_count,
                        created_at= datetime.now()
                    )
                    await self.state_manager.set_source_index_state(index_name, new_state)
                    await asyncio.sleep(self.config.INGESTION_CHECK_WINDOW)
                    continue
                else:
                    
                    if datetime.now() - prev_state.created_at >= timedelta(seconds=self.config.INGESTION_ENFORCE_WINDOW):
                        logger.info("Index has been monitored for the enforce window. Triggering execution if needed.")
                        if prev_state.doc_count != current_count:
                            self._trigger_execution(index_name)
                            break
                    
                # Check if doc count changed
                if current_count != prev_state.doc_count:
                    logger.info("Ingestion detected: document count changed.")
                    await self.state_manager.append_to_timelinestats(index_name, 1)
                    prev_state.doc_count = current_count
                    await self.state_manager.set_source_index_state(prev_state.name, prev_state)           
                else:
                    # Doc count hasn't changed
                    logger.debug("No change detected in document count.")
                    await self.state_manager.append_to_timelinestats(index_name, 0)
                # check if there is stable state [1, 0 ,0 ,0] == [1,0,0,0]
                timeline_stats = await self.state_manager.get_timelinestats(index_name)
                logger.debug(f"Check: {check}, timeline states: {timeline_stats}")
                if timeline_stats[-self.config.INGESTION_STABLE_CHECKS-1:] == [1] + [0]* self.config.INGESTION_STABLE_CHECKS:
                    logger.info(f"Stable ingestion pattern detected. Index '{index_name}' will be executed. Timeline stats: {timeline_stats}")
                    await self._trigger_execution(index_name)
                    break
                logger.debug(f"Waiting for {self.config.INGESTION_CHECK_WINDOW} seconds before the next check.")
                await asyncio.sleep(self.config.INGESTION_CHECK_WINDOW)
            if check >= self.config.INGESTION_STABLE_MAX_CHECKS:
                logger.warning(f"Max checks reached for index '{index_name}', moving on.")
        except Exception as e:
            logger.error(f"Error checking index '{index_name}': {e}")
            
    async def _trigger_execution(self, index_name: str):
        """Trigger execution for all policies using this source"""
        policies = await self.state_manager.get_policies_by_index_name(index_name)
        for p in policies:
            await self.execution_queue.put(ExecutionRecord(
            policy_name=p.name,
            status=ExecutionStatus.QUEUED))
            logger.info(f"Execution request for policy '{p.name}' queued.")
            
        
    async def stop(self):
        """Stop monitoring"""
        self.running = False





class ExecutionWorker:
    def __init__(self, config: Config, state_manager: 'StateManager', es_client: ElasticSearchClient):
        self.config = config
        self.state_manager = state_manager
        self.running = False
        self.es = es_client
    async def execute(self, execution_record: ExecutionRecord):
        self.running = True
        logger.info(f"Starting execution for policy: {execution_record.policy_name}")
        # Stub: execute the policy (API call to be implemented)
        execution_record.status = ExecutionStatus.RUNNING
        # await self.state_manager.record_execution(request)
        task_id = await self.es.execute_enrich_policy(execution_record.policy_name)
        if task_id:
            while True:
                status = await self.es.get_task_status(task_id=task_id)
                if status.get('completed', None) == True:
                    logger.info(f"Execution completed for policy: {execution_record.policy_name} with task_id: {task_id}")
                    break
                elif status.get('completed', None) == False:
                    logger.debug(f"Execution in progress for policy: {execution_record.policy_name} (task_id: {task_id})")
                    logger.debug(f"Waiting {self.config.EXECUTION_CHECK_WINDOW} seconds before checking execution status again.")
                    await asyncio.sleep(self.config.EXECUTION_CHECK_WINDOW)
                else:
                    logger.warning("Task id not found, stopping monitoring for execution completion.")
                    break
        else:
            logger.error(f"No task id returned for policy: {execution_record.policy_name}. Execution may have failed to start.")


    def is_running(self):
        return self.running

class MonitorOrchestrator:
    """Orchestrates multiple MonitorWorkers"""
    def __init__(self, monitor_workers: 'List[MonitorWorker]'):
        self.monitoring_state : Dict['MonitorWorker', List[str]] = {}
        self.monitor_workers = monitor_workers
        for worker in monitor_workers:
            self.monitoring_state[worker] = []
    async def stop_monitoring_for(self, policies: List[EnrichPolicy]):
        # remove indicies from all monitor workers
        for policy in policies:
            source_indices = policy.indices
            for index in source_indices:
                for worker, indicies in self.monitoring_state.items():
                    if index in indicies:
                        indicies.remove(index)
                        await asyncio.create_task(worker.remove_indices_from_monitoring([index]))
                        logger.info(f"Removed index '{index}' from worker {id(worker)}")
    async def start_monitoring_for(self, policies: List[EnrichPolicy]):
        #get all monitor workers with the number of indicies then assign the new indicies to the worker with the least number of indicies
        for policy in policies:
            source_indices = policy.indices
            for index in source_indices:
                least_loaded_worker = min(self.monitoring_state.items(), key=lambda x: len(x[1]))[0]
                self.monitoring_state[least_loaded_worker].append(index)
                await asyncio.create_task(least_loaded_worker.new_indices_to_monitor([index]))
                logger.debug(f"Assigned index '{index}' to worker {id(least_loaded_worker)}")

class StateManager:
    """
    Central state manager - single source of truth
    """
    
    def __init__(self, config: Config, monitor_orch: MonitorOrchestrator):
        self.config = config
        self.monitor_orch = monitor_orch
        self.policies: List[EnrichPolicy] = []
        self.source_states: Dict[str, SourceIndexState] = {}
        self.timeline_stats : Dict[str, List[int]] = {}
        self._lock = asyncio.Lock()
    async def get_timelinestats(self, index_name: str) -> Optional[List[int]]:
        async with self._lock:
            try:
                return self.timeline_stats[index_name]
            except Exception as e:
                logger.warning(f"Error getting timeline stats for index '{index_name}', returning None.")
                return None
    async def init_timeline_stats(self, index_name: str):
        async with self._lock:
            self.timeline_stats[index_name] = []
    async def append_to_timelinestats(self, index_name:str, value:int):
        async with self._lock:
            if value in (0,1):
                self.timeline_stats[index_name].append(value)
            else:
                logger.error(f"Invalid value for timeline stats: {value}. Please enter 1 for ingesting or 0 for not ingesting.")   
    async def get_policy_by_name(self, policy_name):
        try: 
            policy = self.policies[policy_name]
            return policy
        except Exception as e:
            return None
    
    async def check_policies(self, policies: List[EnrichPolicy]):
        logger.debug(f"Checking for policy changes...")
        async with self._lock:
            policies_current = set(self.policies)
        policies_incoming = set(policies)
        policies_to_be_added = policies_incoming - policies_current
        policies_to_be_deleted = policies_current - policies_incoming

        
        if policies_to_be_added:
            logger.info(f"Policies to be added: {policies_to_be_added}")
            await self.add_policies(list(policies_to_be_added))
            await self.monitor_orch.start_monitoring_for(list(policies_to_be_added))
        if policies_to_be_deleted:
            logger.info(f"Policies to be removed: {policies_to_be_deleted}")
            await self.remove_policies([p.name for p in policies_to_be_deleted])
            await self.monitor_orch.stop_monitoring_for(list(policies_to_be_deleted))
        

    
    async def add_policies(self, policies: List[EnrichPolicy]):
        """add policies"""
        async with self._lock:
            self.policies.extend(policies)
    
    async def remove_policies(self, policies: List[EnrichPolicy]):
        """Remove policies"""
        async with self._lock:
            self.policies = [p for p in self.policies if p not in policies]
    
                   
    async def get_source_index_state(self, index_name: str) -> Optional[SourceIndexState]:
        """Get source index state"""
        async with self._lock:
            return self.source_states.get(index_name, None)
        
    async def set_source_index_state(self, index_name: str, source_index_state:SourceIndexState):
        """Update source index state"""
        async with self._lock:
            self.source_states[index_name] = source_index_state
    async def get_policies_by_index_name(self, index_name:str) -> List[Optional[EnrichPolicy]]:
        async with self._lock:
            policies = []
            for p in self.policies:
                if index_name in p.indices:
                    policies.append(p)
        return policies
    async def can_execute(self, policy_name: str) -> bool:
        """Check if policy can be executed (cooldown period)"""
        async with self._lock:
            last_exec = self.last_execution_times.get(policy_name)
            if last_exec is None:
                return True
            elapsed = datetime.now() - last_exec
            return elapsed.total_seconds() >= self.config.MIN_EXECUTION_INTERVAL
            
    async def get_running_executions_count(self) -> int:
        """Get count of currently running executions"""
        async with self._lock:
            return sum(
                1 for e in self.executions.values()
                if e.status == ExecutionStatus.RUNNING
            )
            
    async def record_execution(self, record: ExecutionRecord):
        """Record an execution"""
        async with self._lock:
            self.executions[record.policy_name] = record
            if record.status == ExecutionStatus.RUNNING:
                self.last_execution_times[record.policy_name] = datetime.now()
    async def get_source_state_by_name(self, source_index_name):
        """get source index state"""
        async with self._lock:
            try:
                return self.source_states[source_index_name]
            except Exception as e: 
                return None
    async def save_state(self):
        """Persist state to disk"""
        async with self._lock:
            state_data = {
                "policies": {
                    name: {
                        "name": p.name,
                        "source_indices": p.source_indices,
                        "status": p.status.value,
                        "last_seen": p.last_seen.isoformat()
                    }
                    for name, p in self.policies.items()
                },
                "last_execution_times": {
                    name: dt.isoformat()
                    for name, dt in self.last_execution_times.items()
                },
                "source_states": {
                    name: {
                        "name": s.name,
                        "doc_count": s.doc_count,
                        "last_modified": s.last_modified.isoformat() if s.last_modified else None,
                        "is_ingesting": s.is_ingesting,
                        "ingestion_start": s.ingestion_start.isoformat() if s.ingestion_start else None
                    }
                    for name, s in self.source_states.items()
                }
            }
            
            Path(self.config.STATE_PERSISTENCE_FILE).write_text(json.dumps(state_data, indent=2))



class PolicyDiscoveryService:
    """
    Discovers enrich policies from Elasticsearch every X seconds and communicate them to state manager.
    """
    
    def __init__(self, es_client: ElasticSearchClient, state_manager: StateManager, config: Config):
        self.es_client = es_client
        self.state_manager = state_manager
        self.config = config
        self.running = False
        
    async def run(self):
        """Main loop for policy discovery"""
        self.running = True
        logger.info("Policy Discovery Service started.")
        
        while self.running:
            try:
                await self._discover_policies()
                await asyncio.sleep(self.config.POLICY_DISCOVERY_INTERVAL)
            except Exception as e:
                logger.error(f"Error in policy discovery loop: {e}")
                await asyncio.sleep(10)
                
    async def _discover_policies(self):
        """Discover policies"""
        try:
            policies = await self.es_client.get_enrich_policies()
            logger.info(f"Policy discovery completed. {len(policies)} policy[ies] found.")
            await self.state_manager.check_policies(policies)
        except Exception as e:
            logger.error(f"Error during policy discovery: {e}")
            
    async def stop(self):
        """Stop the service"""
        self.running = False





    

class ExecutionScheduler:
    """
    Schedules policy executions
    Enforces cooldown periods and concurrency limits
    """
    
    def __init__(
        self,
        es_client: ElasticSearchClient,
        state_manager: StateManager,
        config: Config,
        execution_queue: asyncio.Queue,
        execution_workers: List[ExecutionWorker]
    ):
        self.es_client = es_client
        self.state_manager = state_manager
        self.config = config
        self.execution_queue = execution_queue
        self.execution_workers = execution_workers
        self.running = False
        
    async def run(self):
        """Main scheduling loop"""
        self.running = True

        
        while self.running:
            try:
                # Get execution request from queue
                request: ExecutionRecord = await self.execution_queue.get()
                # get the execution worker Queue that is idle
                idle_worker = next((worker for worker in self.execution_workers if not worker.is_running()), None)
                if idle_worker:
                    await idle_worker.execute(request)
                else:
                    logger.warning("No idle execution workers available. Execution request will wait in the queue.")
            except Exception as e:
                logger.error(f"Error in execution scheduler: {e}")
                
    
            
    async def stop(self):
        """Stop the scheduler"""
        self.running = False



async def main():
    """Main entry point (skeleton)"""
    config = Config()
    es_client = ElasticSearchClient(config)
    execution_queue: asyncio.Queue[ExecutionRecord] = asyncio.Queue()

    # Initialize state_manager first
    state_manager = StateManager(config, None)
    monitor_workers = [MonitorWorker(es=es_client, config=config, state_manager=state_manager, execution_queue=execution_queue) for _ in range(config.MAX_CONCURRENT_MONITOR_WORKERS)]
    monitor_orch = MonitorOrchestrator(monitor_workers)
    state_manager.monitor_orch = monitor_orch

    execution_workers = [ExecutionWorker(config=config, state_manager=state_manager) for _ in range(config.MAX_CONCURRENT_EXECUTION_WORKERS)]

    # Create services
    policy_discovery = PolicyDiscoveryService(es_client, state_manager, config)
    scheduler = ExecutionScheduler(es_client=es_client, state_manager=state_manager, config=config, execution_queue=execution_queue, execution_workers=execution_workers)

    # Start services
    tasks = [
        asyncio.create_task(policy_discovery.run(), name="PolicyDiscovery"),
        asyncio.create_task(scheduler.run(), name="ExecutionScheduler"),
    ]
    
    for worker in monitor_workers:
        tasks.append(asyncio.create_task(worker.run(), name=f"MonitorWorker-{id(worker)}"))

    try:
        await asyncio.gather(*tasks)
    except KeyboardInterrupt:
        await policy_discovery.stop()


async def test_client():
    config = Config()
    es_client = ElasticSearchClient(config)
    resp = await es_client.get_thread_pool()
    config.set_min_execution_workers(resp)
    # Initialize state_manager first
    state_manager = StateManager(config, None)
    execution_queue: asyncio.Queue[ExecutionRecord] = asyncio.Queue()
    monitor_workers = [MonitorWorker(es=es_client, config=config, state_manager=state_manager, execution_queue=execution_queue) for _ in range(config.MAX_CONCURRENT_MONITOR_WORKERS)]
    monitor_orch = MonitorOrchestrator(monitor_workers)
    state_manager.monitor_orch = monitor_orch

    execution_workers = [ExecutionWorker(config=config, state_manager=state_manager, es_client=es_client) for _ in range(config.MAX_CONCURRENT_EXECUTION_WORKERS)]
    # Create services
    policy_discovery = PolicyDiscoveryService(es_client, state_manager, config)
    scheduler = ExecutionScheduler(es_client=es_client, state_manager=state_manager, config=config, execution_queue=execution_queue, execution_workers=execution_workers)

    # Start services
    tasks = [
        asyncio.create_task(policy_discovery.run(), name="PolicyDiscovery"),
        asyncio.create_task(scheduler.run(), name="ExecutionScheduler")

    ]
    
    for worker in monitor_workers:
        tasks.append(asyncio.create_task(worker.run(), name=f"MonitorWorker-{id(worker)}"))

    try:
        await asyncio.gather(*tasks)
    except KeyboardInterrupt:
        logger.info("Shutting down test client and stopping all services.")
        await policy_discovery.stop()
        for worker in monitor_workers:
            await worker.stop()



if __name__ == "__main__":
    asyncio.run(test_client())
