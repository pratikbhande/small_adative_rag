# config.py
"""Configuration for Local Neural-RL Adaptive RAG - OPTIMIZED"""

from pathlib import Path
import os
from dotenv import load_dotenv

load_dotenv()

# Paths
BASE_DIR = Path("./data")
VECTOR_DB_PATH = BASE_DIR / "chroma_db_local"
RL_DATA_PATH = BASE_DIR / "rl_data"
LOGS_PATH = BASE_DIR / "logs"
MODELS_PATH = BASE_DIR / "models"
DEMO_DATA_PATH = BASE_DIR / "demo_sessions"

# Create directories
for path in [BASE_DIR, VECTOR_DB_PATH, RL_DATA_PATH, LOGS_PATH, MODELS_PATH, DEMO_DATA_PATH]:
    path.mkdir(parents=True, exist_ok=True)

# Ollama Configuration
OLLAMA_HOST = "http://localhost:11434"
OLLAMA_MODEL = "gemma3:1b"  # Your model
OLLAMA_TEMPERATURE = 0.7

# Embedding Configuration
SENTENCE_TRANSFORMER_MODEL = "all-MiniLM-L6-v2"  # 384 dimensions, fast
EMBEDDING_DIM = 384

# Text Processing
CHUNK_SIZE = 500
CHUNK_OVERLAP = 50

# Multi-Dimensional Query Classification
INTENT_TYPES = [
    "definition",
    "explanation",
    "procedure",
    "comparison",
    "analysis",
    "factual"
]

DEPTH_LEVELS = ["surface", "moderate", "comprehensive"]
SCOPE_TYPES = ["specific", "broad"]

# Response Strategies
STRATEGIES = ["concise", "detailed", "structured", "example_driven", "analytical"]
STRATEGY_K_VALUES = {
    "concise": 3,
    "detailed": 5,
    "structured": 4,
    "example_driven": 4,
    "analytical": 6
}

# Neural Network Configuration
NEURAL_INPUT_DIM = 424  # 384 + 11 + 11 + 8(intent_hash) + 5 + 3 + 2
INTENT_HASH_SIZE = 8  # NEW: 384 + 11 + 16 + 6 + 5 (added features!)
NEURAL_HIDDEN_DIMS = [256, 128, 64]  # Deeper network for complex patterns
NEURAL_OUTPUT_DIM = len(STRATEGIES)
NEURAL_DROPOUT = 0.3  # Higher dropout for better generalization
NEURAL_LEARNING_RATE = 0.0003  # Slightly higher for faster learning
NEURAL_GAMMA = 0.97

# RL Parameters - FIXED FOR PROPER LEARNING
BATCH_SIZE = 8  # Balanced batch size
TRAINING_BUFFER_SIZE = 100
MIN_BUFFER_FOR_TRAINING = 5
TARGET_UPDATE_FREQUENCY = 10

# ============================================================
# EPSILON CONFIGURATION - FIXED
# ============================================================
EPSILON_START = 0.95          # Very high initial exploration
EPSILON_MIN = 0.10            # Lower minimum for better exploitation
EPSILON_DECAY = 0.985         # SLOWER decay for stable learning
EPSILON_DRIFT_BOOST = 1.3     # Conservative boost (was 1.5)
TEMPERATURE_SAMPLING = 1.2   # 50% boost on concept drift
TEMPERATURE_SAMPLING = 1.2

def get_adaptive_epsilon_params(num_queries: int) -> dict:
    """Adaptive epsilon based on training length"""
    if num_queries <= 50:
        return {
            'decay': 0.97,
            'start': 0.90,
            'min': 0.15,
            'description': 'Aggressive exploration for short training'
        }
    elif num_queries <= 100:
        return {
            'decay': 0.98,
            'start': 0.85,
            'min': 0.12,
            'description': 'Balanced exploration for medium training'
        }
    elif num_queries <= 200:
        return {
            'decay': 0.98,
            'start': 0.80,
            'min': 0.12,
            'description': 'Gradual exploration for long training'
        }
    else:
        return {
            'decay': 0.99,
            'start': 0.75,
            'min': 0.10,
            'description': 'Very slow decay for extensive training'
        }

# Real-Time Training
REALTIME_TRAINING_ENABLED = True
REALTIME_TRAINING_THRESHOLD = 5
REALTIME_AUTO_SAVE_FREQUENCY = 10

# Experience Replay
REPLAY_ALPHA = 0.6
REPLAY_BETA_START = 0.4
REPLAY_BETA_FRAMES = 100

# ============================================================
# REWARD SHAPING - IMPROVED
# ============================================================
REWARD_SHAPING = {
    'correct_primary': 1.0,       # Perfect match
    'correct_acceptable': 0.5,    # Good alternative - still positive signal
    'wrong_family': 0.0,          # Neutral - not helping but not hurting
    'wrong_strategy': -0.3        # Softer penalty to reduce variance
}

# Legacy rewards (for compatibility)
POSITIVE_REWARD = 1.0
NEGATIVE_REWARD = -0.3 # SOFTER PENALTY

# ============================================================
# CONCEPT DRIFT DETECTION - TUNED
# ============================================================
DRIFT_WINDOW_SIZE = 15          # Larger window for stability
DRIFT_REFERENCE_SIZE = 30       # Larger baseline for accuracy
DRIFT_THRESHOLD = 2.5             # Sensitivity (higher = less sensitive)

# Warm-Start
WARM_START_ENABLED = True
WARM_START_EXPLORATION_BONUS = 0.2
WARM_START_MINIMUM_PER_STRATEGY = 2

# Visualization
PLOT_COLORS = {
    "concise": "#FF6B6B",
    "detailed": "#4ECDC4",
    "structured": "#45B7D1",
    "example_driven": "#FFA07A",
    "analytical": "#98D8C8"
}

INTENT_COLORS = {
    "definition": "#E74C3C",
    "explanation": "#3498DB",
    "procedure": "#2ECC71",
    "comparison": "#F39C12",
    "analysis": "#9B59B6",
    "factual": "#1ABC9C"
}

# OpenAI Configuration
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
OPENAI_MODEL = "gpt-4o-mini"

# ============================================================
# INTENT-STRATEGY MAPPING - ENHANCED
# ============================================================
INTENT_STRATEGY_RULES = {
    "definition": {
        "primary": ["concise"],
        "acceptable": ["structured"],
        "family": ["concise", "structured"],
        "description": "What is X? Define Y"
    },
    "explanation": {
        "primary": ["detailed", "example_driven"],
        "acceptable": ["analytical"],
        "family": ["detailed", "example_driven", "analytical"],
        "description": "How does X work? Why Y?"
    },
    "procedure": {
        "primary": ["structured"],
        "acceptable": ["detailed"],
        "family": ["structured", "detailed"],
        "description": "How to do X? Steps for Y"
    },
    "comparison": {
        "primary": ["analytical"],
        "acceptable": ["detailed", "structured"],
        "family": ["analytical", "detailed", "structured"],
        "description": "Compare X and Y"
    },
    "analysis": {
        "primary": ["analytical"],
        "acceptable": ["detailed"],
        "family": ["analytical", "detailed"],
        "description": "Analyze X, Evaluate Y"
    },
    "factual": {
        "primary": ["concise"],
        "acceptable": ["detailed"],
        "family": ["concise", "detailed"],
        "description": "When did X? What is the data?"
    }
}

# Training Configuration
TRAINING_QUERY_COUNTS = [25, 50, 75, 100, 125, 150, 200]
AUTO_TRAINING_DELAY = 0.5
CHECKPOINT_METRICS_FILE = "checkpoint_metrics.json"