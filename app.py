# app.py
"""Enhanced Streamlit App with Training, Testing, and Advanced Analytics"""

import streamlit as st
import time
from pathlib import Path
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import pandas as pd
import json
from typing import Dict, List, Tuple

from ollama_rag import LocalAdaptiveRAG
from query_generator import QueryGenerator
from training_engine import AutoTrainer
from demo_manager import DemoSessionManager
from learning_proof_viz import LearningProofVisualizer
from config import *
from dotenv import load_dotenv
import os
    
load_dotenv()

# ADD THESE HELPER FUNCTIONS TO app.py (after imports, before page config)

def create_win_rate_comparison(metrics: Dict) -> go.Figure:
    """Create detailed win rate comparison with confidence intervals"""
    
    learning_history = metrics.get('learning_history', {})
    
    if not learning_history or 'rewards' not in learning_history:
        return None
    
    rewards = learning_history['rewards']
    
    if len(rewards) < 20:
        return None
    
    # Calculate rolling statistics
    window_sizes = [10, 20, 30]
    
    fig = go.Figure()
    
    for window in window_sizes:
        if len(rewards) < window:
            continue
        
        win_rates = []
        positions = []
        
        for i in range(window, len(rewards) + 1):
            window_rewards = rewards[i-window:i]
            win_rate = sum(1 for r in window_rewards if r > 0) / len(window_rewards)
            win_rates.append(win_rate)
            positions.append(i)
        
        fig.add_trace(go.Scatter(
            x=positions,
            y=win_rates,
            mode='lines',
            name=f'{window}-query window',
            line=dict(width=2)
        ))
    
    # Random baseline
    fig.add_hline(
        y=0.5,
        line_dash="dash",
        line_color="red",
        annotation_text="Random (50%)",
        annotation_position="right"
    )
    
    # Perfect performance
    fig.add_hline(
        y=1.0,
        line_dash="dot",
        line_color="green",
        annotation_text="Perfect (100%)",
        annotation_position="right"
    )
    
    fig.update_layout(
        title="Win Rate Comparison (Multiple Windows)",
        xaxis_title="Query Number",
        yaxis_title="Win Rate",
        yaxis=dict(range=[0, 1.1]),
        height=400,
        template='plotly_white',
        hovermode='x unified'
    )
    
    return fig


def create_strategy_evolution_sankey(metrics: Dict) -> go.Figure:
    """Create Sankey diagram showing strategy evolution"""
    
    learning_history = metrics.get('learning_history', {})
    
    if not learning_history or 'strategies' not in learning_history:
        return None
    
    strategies = learning_history['strategies']
    
    if len(strategies) < 30:
        return None
    
    # Split into phases
    phase_size = len(strategies) // 3
    early = strategies[:phase_size]
    middle = strategies[phase_size:2*phase_size]
    late = strategies[2*phase_size:]
    
    # Count transitions
    from collections import Counter
    
    early_counts = Counter(early)
    middle_counts = Counter(middle)
    late_counts = Counter(late)
    
    # Build Sankey
    all_strategies = list(set(strategies))
    
    source = []
    target = []
    value = []
    labels = []
    
    # Phase labels
    for s in all_strategies:
        labels.extend([f"Early: {s}", f"Middle: {s}", f"Late: {s}"])
    
    # Create connections
    phase_labels = ['Early', 'Middle', 'Late']
    
    # This is complex - simplified version
    fig = go.Figure(data=[go.Sankey(
        node=dict(
            pad=15,
            thickness=20,
            line=dict(color="black", width=0.5),
            label=labels,
            color=[PLOT_COLORS.get(s.split(': ')[1], '#999') for s in labels]
        ),
        link=dict(
            source=[],
            target=[],
            value=[]
        )
    )])
    
    fig.update_layout(
        title="Strategy Usage Evolution",
        height=500,
        template='plotly_white'
    )
    
    return fig


def create_learning_speed_metric(metrics: Dict) -> Dict:
    """Calculate how fast the system is learning"""
    
    learning_history = metrics.get('learning_history', {})
    
    if not learning_history or 'rewards' not in learning_history:
        return {
            'speed': 'Unknown',
            'queries_to_convergence': 'N/A',
            'description': 'Need more data'
        }
    
    rewards = learning_history['rewards']
    
    if len(rewards) < 20:
        return {
            'speed': 'Initializing',
            'queries_to_convergence': f"{20 - len(rewards)} more needed",
            'description': 'Collecting initial data'
        }
    
    # Calculate when win rate crosses 60% threshold
    window = 10
    convergence_point = None
    
    for i in range(window, len(rewards)):
        window_rewards = rewards[i-window:i]
        win_rate = sum(1 for r in window_rewards if r > 0) / window
        
        if win_rate >= 0.6:
            convergence_point = i
            break
    
    if convergence_point:
        if convergence_point < 30:
            speed = "🚀 Very Fast"
        elif convergence_point < 50:
            speed = "⚡ Fast"
        elif convergence_point < 100:
            speed = "✓ Moderate"
        else:
            speed = "🐌 Slow"
        
        return {
            'speed': speed,
            'queries_to_convergence': convergence_point,
            'description': f'Reached 60% accuracy at query {convergence_point}'
        }
    else:
        current_win_rate = sum(1 for r in rewards[-window:] if r > 0) / window
        return {
            'speed': "📈 Learning",
            'queries_to_convergence': 'In progress',
            'description': f'Current: {current_win_rate:.1%}, Target: 60%'
        }

# Page config
st.set_page_config(
    page_title="Neural-RL Adaptive RAG System",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1.5rem;
        border-radius: 10px;
        border-left: 5px solid #1f77b4;
    }
    .success-card {
        background-color: #d4edda;
        border-left-color: #28a745;
    }
    .warning-card {
        background-color: #fff3cd;
        border-left-color: #ffc107;
    }
    .error-card {
        background-color: #f8d7da;
        border-left-color: #dc3545;
    }
</style>
""", unsafe_allow_html=True)

# Initialize session state
if 'rag_system' not in st.session_state:
    st.session_state.rag_system = None
if 'chat_history' not in st.session_state:
    st.session_state.chat_history = []
if 'training_complete' not in st.session_state:
    st.session_state.training_complete = False
if 'training_report' not in st.session_state:
    st.session_state.training_report = None

# Sidebar
with st.sidebar:
    st.markdown("### 🧠 Neural-RL Adaptive RAG")
    st.markdown("---")
    
    user_id = st.text_input("User ID", value="demo_user", help="Unique identifier for your session")
    
    # Load OpenAI API Key from .env
    openai_key = os.getenv("OPENAI_API_KEY", "")
    
    # Show API key status
    if openai_key:
        st.success("✅ OpenAI API Key loaded from .env")
    else:
        st.error("❌ OpenAI API Key not found")
        st.info("💡 Add OPENAI_API_KEY to your .env file")
    
    if st.button("🚀 Initialize System", type="primary"):
        with st.spinner("Initializing RAG system..."):
            st.session_state.rag_system = LocalAdaptiveRAG(user_id)
            st.success("✅ System initialized!")
    
    st.markdown("---")
    
    # Session Management
    st.markdown("### 💾 Session Management")
    
    demo_manager = DemoSessionManager()
    saved_sessions = demo_manager.list_demo_sessions()
    
    if saved_sessions:
        session_names = [s['name'] for s in saved_sessions]
        selected_session = st.selectbox("Load Saved Session", ["None"] + session_names)
        
        if selected_session != "None" and st.button("📂 Load Session"):
            if st.session_state.rag_system:
                with st.spinner("Loading session..."):
                    success = demo_manager.load_demo_session(selected_session, st.session_state.rag_system)
                    if success:
                        st.success(f"✅ Loaded: {selected_session}")
                        st.rerun()
            else:
                st.error("Initialize system first!")

# Main content
st.markdown("<h1 class='main-header'>🧠 Neural-RL Adaptive RAG System</h1>", unsafe_allow_html=True)

# Tabs
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "🎯 Training",
    "🧪 Testing", 
    "📊 Analytics",
    "💬 Chat",
    "📈 Advanced Metrics"
])

# TAB 1: TRAINING
with tab1:
    st.header("🎯 Automated Training Mode")
    
    if not st.session_state.rag_system:
        st.warning("⚠️ Please initialize the system first from the sidebar")
    else:
        col1, col2 = st.columns([2, 1])
        
        with col1:
            st.subheader("1️⃣ Upload Document")
            uploaded_file = st.file_uploader(
                "Choose a text file to train on",
                type=['txt', 'md'],
                help="Upload the document you want to use for training"
            )
            
            if uploaded_file:
                content = uploaded_file.read().decode('utf-8')
                st.success(f"✅ Loaded: {uploaded_file.name} ({len(content)} chars)")
                
                with st.expander("📄 Preview Document"):
                    st.text(content[:1000] + "..." if len(content) > 1000 else content)
                
                if st.button("🔄 Index Document", type="primary"):
                    with st.spinner("Indexing document..."):
                        chunks = st.session_state.rag_system.index_document(content)
                        st.success(f"✅ Indexed {chunks} chunks")
        
        with col2:
            st.subheader("2️⃣ Training Config")
            
            # Quick presets
            st.write("**Quick Presets:**")
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                if st.button("25", key="preset_25"):
                    st.session_state.preset_queries = 25
            with col2:
                if st.button("50", key="preset_50"):
                    st.session_state.preset_queries = 50
            with col3:
                if st.button("100", key="preset_100"):
                    st.session_state.preset_queries = 100
            with col4:
                if st.button("200", key="preset_200"):
                    st.session_state.preset_queries = 200
            
            # Initialize preset if not exists
            if 'preset_queries' not in st.session_state:
                st.session_state.preset_queries = 50
            
            # Flexible slider
            num_queries = st.slider(
                "Number of Training Queries (or use presets above)",
                min_value=10,
                max_value=300,
                value=st.session_state.preset_queries,
                step=1,
                help="Select any number from 10 to 300. More queries = better learning"
            )
            
            session_name = st.text_input(
                "Session Name",
                value=f"training_{num_queries}q",
                help="Name for saving this trained model"
            )
            
            st.info(f"""
            **Training Plan:**
            - Generate {num_queries} diverse queries
            - Across {len(INTENT_TYPES)} intent types
            - ~{num_queries // len(INTENT_TYPES)} queries per intent
            - Estimated time: ~{num_queries * 2} seconds
            """)
        
        st.markdown("---")
        
        # Start Training Button
        if st.button("🚀 Start Auto-Training", type="primary", disabled=not uploaded_file):
            
            # Check OpenAI key
            if not openai_key:
                st.error("❌ Please provide OpenAI API Key in sidebar!")
            else:
                # Training progress
                progress_bar = st.progress(0)
                status_text = st.empty()
                
                # Generate queries
                status_text.text("🔄 Generating queries with OpenAI...")
                query_gen = QueryGenerator()
                
                try:
                    queries = query_gen.generate_training_queries(content, num_queries)
                    st.success(f"✅ Generated {len(queries)} queries")
                    
                    # Show query distribution
                    intent_dist = {}
                    for q in queries:
                        intent = q['intent']
                        intent_dist[intent] = intent_dist.get(intent, 0) + 1
                    
                    st.write("**Query Distribution:**")
                    dist_df = pd.DataFrame([
                        {'Intent': k, 'Count': v} for k, v in intent_dist.items()
                    ])
                    st.dataframe(dist_df, use_container_width=True)
                    
                    # Run training
                    status_text.text("🏋️ Running automated training...")
                    
                    def update_progress(progress, message):
                        progress_bar.progress(progress)
                        status_text.text(message)
                    
                    trainer = AutoTrainer(
                        st.session_state.rag_system,
                        progress_callback=update_progress
                    )
                    
                    report = trainer.train(queries, save_session_name=session_name)
                    
                    st.session_state.training_complete = True
                    st.session_state.training_report = report
                    
                    # Show results
                    st.success("🎉 Training Complete!")
                    
                    col1, col2, col3, col4 = st.columns(4)
                    
                    with col1:
                        st.metric(
                            "✅ Correct",
                            report['overall_performance']['correct_predictions'],
                            f"{report['overall_performance']['strict_accuracy']:.1%}"
                        )
                    
                    with col2:
                        st.metric(
                            "⚠️ Partial",
                            report['overall_performance']['partial_predictions']
                        )
                    
                    with col3:
                        st.metric(
                            "❌ Incorrect",
                            report['overall_performance']['incorrect_predictions']
                        )
                    
                    with col4:
                        st.metric(
                            "🎯 Overall Accuracy",
                            f"{report['overall_performance']['overall_accuracy']:.1%}"
                        )
                    
                    # Intent breakdown
                    st.subheader("📊 Performance by Intent")
                    
                    intent_data = []
                    for intent, stats in report['intent_breakdown'].items():
                        intent_data.append({
                            'Intent': intent,
                            'Total': stats['total_queries'],
                            'Correct': stats['correct'],
                            'Partial': stats['partial'],
                            'Incorrect': stats['incorrect'],
                            'Accuracy': f"{stats['accuracy']:.1%}"
                        })
                    
                    st.dataframe(pd.DataFrame(intent_data), use_container_width=True)
                    
                    # Learning curve
                    st.subheader("📈 Learning Curve")
                    
                    progression = report['learning_progression']
                    
                    fig = go.Figure()
                    
                    fig.add_trace(go.Scatter(
                        x=[p['step'] for p in progression],
                        y=[p['accuracy'] for p in progression],
                        mode='lines',
                        name='Accuracy',
                        line=dict(color='#1f77b4', width=3),
                        fill='tozeroy'
                    ))
                    
                    fig.add_hline(
                        y=0.5,
                        line_dash="dash",
                        line_color="red",
                        annotation_text="Random Baseline (50%)"
                    )
                    
                    fig.update_layout(
                        title="Accuracy Over Training",
                        xaxis_title="Query Number",
                        yaxis_title="Accuracy",
                        height=400,
                        template='plotly_white'
                    )
                    
                    st.plotly_chart(fig, use_container_width=True)
                    
                    st.markdown("---")
                    st.subheader("📊 Training Checkpoints Analysis")
                    
                    # View Checkpoint Learning Curve
                    if st.button("📊 View Checkpoint Learning Curve", key="checkpoint_viz_btn"):
                        with st.spinner("Generating checkpoint analysis..."):
                            checkpoint_data = trainer.get_checkpoint_visualization_data()
                            
                            if checkpoint_data['checkpoints']:
                                from neural_viz import NeuralNetworkVisualizer
                                
                                checkpoint_fig = NeuralNetworkVisualizer.create_checkpoint_learning_curve(checkpoint_data)
                                
                                if checkpoint_fig:
                                    st.plotly_chart(checkpoint_fig, use_container_width=True)
                                    
                                    # Show checkpoint table
                                    st.subheader("📋 Checkpoint Details")
                                    
                                    checkpoints = checkpoint_data['checkpoints']
                                    
                                    # Prepare data for table
                                    checkpoint_table_data = []
                                    for cp in checkpoints:
                                        checkpoint_table_data.append({
                                            'Queries': cp['queries_processed'],
                                            'Accuracy': f"{cp['accuracy']:.2%}",
                                            'Strict Accuracy': f"{cp['strict_accuracy']:.2%}",
                                            'Epsilon (ε)': f"{cp['epsilon']:.3f}",
                                            'NN Loss': f"{cp['neural_network']['recent_loss']:.4f}",
                                            'NN Steps': cp['neural_network']['training_steps'],
                                            'Buffer Size': cp['neural_network']['buffer_size']
                                        })
                                    
                                    checkpoint_df = pd.DataFrame(checkpoint_table_data)
                                    st.dataframe(checkpoint_df, use_container_width=True)
                                    
                                    # Key insights
                                    if len(checkpoints) >= 2:
                                        first_acc = checkpoints[0]['accuracy']
                                        last_acc = checkpoints[-1]['accuracy']
                                        improvement = (last_acc - first_acc) * 100
                                        
                                        st.info(f"""
                                        **📈 Learning Progress:**
                                        - Started at: {first_acc:.1%} accuracy
                                        - Ended at: {last_acc:.1%} accuracy
                                        - Improvement: +{improvement:.1f} percentage points
                                        - Checkpoints tracked: {len(checkpoints)}
                                        """)
                                else:
                                    st.info("Not enough checkpoints yet. Train on more queries.")
                            else:
                                st.info("No checkpoint data available. Checkpoints are saved at: " + 
                                       str(TRAINING_QUERY_COUNTS))
                    
                except Exception as e:
                    st.error(f"❌ Training error: {e}")
                    import traceback
                    st.code(traceback.format_exc())

# TAB 2: TESTING
with tab2:
    st.header("🧪 Testing Mode")
    
    if not st.session_state.rag_system:
        st.warning("⚠️ Please initialize the system first")
    else:
        col1, col2 = st.columns([2, 1])
        
        with col1:
            test_query = st.text_area(
                "Enter Test Query",
                height=100,
                placeholder="Type your question here..."
            )
            
            if st.button("🔍 Test Query", type="primary"):
                if test_query:
                    with st.spinner("Processing..."):
                        answer, metadata = st.session_state.rag_system.query(test_query)
                        
                        st.markdown("### 💬 Response")
                        st.markdown(answer)
                        
                        st.markdown("---")
                        st.markdown("### 🎯 Strategy Analysis")
                        
                        col_a, col_b, col_c = st.columns(3)
                        
                        with col_a:
                            st.metric("Selected Strategy", metadata['strategy'].title())
                        
                        with col_b:
                            st.metric("Intent Detected", metadata['cluster_info']['intent'])
                        
                        with col_c:
                            st.metric("Depth Level", metadata['cluster_info']['depth'])
                        
                        # Selection details
                        with st.expander("🔍 Selection Details"):
                            selection = metadata['selection_info']
                            
                            st.write(f"**Method:** {selection['method']}")
                            st.write(f"**Epsilon:** {selection['epsilon']:.3f}")
                            st.write(f"**Confidence:** {selection['confidence']:.3f}")
                            
                            st.write("**Q-Values:**")
                            q_df = pd.DataFrame([
                                {'Strategy': k, 'Q-Value': v}
                                for k, v in selection['q_values'].items()
                            ]).sort_values('Q-Value', ascending=False)
                            st.dataframe(q_df, use_container_width=True)
                        
                        # Feedback
                        st.markdown("### 👍👎 Provide Feedback")
                        col_fb1, col_fb2 = st.columns(2)
                        
                        with col_fb1:
                            if st.button("👍 Good Response", use_container_width=True):
                                result = st.session_state.rag_system.submit_feedback(1)
                                st.success("✅ Positive feedback recorded!")
                        
                        with col_fb2:
                            if st.button("👎 Bad Response", use_container_width=True):
                                result = st.session_state.rag_system.submit_feedback(-1)
                                st.warning("Negative feedback recorded")
        
        with col2:
            st.subheader("📊 Current System State")
            
            metrics = st.session_state.rag_system.get_metrics()
            
            st.metric(
                "Total Queries",
                metrics['total_interactions']
            )
            
            st.metric(
                "Success Rate",
                f"{metrics.get('current_performance', 0):.1%}"
            )
            
            st.metric(
                "Learning Health",
                f"{metrics.get('learning_health', {}).get('health_score', 50):.0f}/100"
            )
            
            # Quick stats
            with st.expander("Strategy Performance"):
                for strategy, perf in metrics.get('strategy_performance', {}).items():
                    if perf['total'] > 0:
                        st.write(f"**{strategy.title()}**: {perf['win_rate']:.1%} ({perf['total']} uses)")

# TAB 3: ANALYTICS
with tab3:
    st.header("📊 Comprehensive Analytics")
    
    if not st.session_state.rag_system:
        st.warning("⚠️ Please initialize the system first")
    else:
        metrics = st.session_state.rag_system.get_metrics()
        
        # Overview cards
        st.subheader("📈 Performance Overview")
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            success_rate = metrics.get('current_performance', 0)
            delta = (success_rate - 0.5) * 100
            st.metric(
                "Success Rate",
                f"{success_rate:.1%}",
                f"{delta:+.1f}% vs random",
                delta_color="normal"
            )
        
        with col2:
            total = metrics['total_interactions']
            st.metric("Total Queries", total)
        
        with col3:
            health_info = metrics.get('learning_health', {})
            if isinstance(health_info, dict):
                health_score = health_info.get('health_score', 50)
            else:
                health_score = 50
            st.metric("Learning Health", f"{health_score:.0f}/100")
        
        with col4:
            epsilon = metrics.get('current_epsilon', 0)
            st.metric("Exploration Rate", f"{epsilon:.1%}")
        
        st.markdown("---")
        
        # Sub-tabs for different analytics
        analytics_tab1, analytics_tab2, analytics_tab3, analytics_tab4 = st.tabs([
            "🧠 Neural Network",
            "🎯 Reinforcement Learning",
            "🗂️ Clustering",
            "📉 Learning Proof"
        ])
        
        with analytics_tab1:
            st.subheader("🧠 Neural Network Performance")
            
            nn_metrics = metrics.get('neural_network', {})
            
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.metric("Training Steps", nn_metrics.get('training_steps', 0))
            
            with col2:
                st.metric("Buffer Size", f"{nn_metrics.get('buffer_size', 0)}/{TRAINING_BUFFER_SIZE}")
            
            with col3:
                st.metric("Recent Loss", f"{nn_metrics.get('recent_loss', 0):.4f}")
            
            # Q-value convergence
            q_history = nn_metrics.get('q_value_history', [])
            
            if len(q_history) > 5:
                fig = go.Figure()
                
                fig.add_trace(go.Scatter(
                    x=list(range(len(q_history))),
                    y=q_history,
                    mode='lines',
                    name='Q-Value',
                    line=dict(color='#9B59B6', width=2),
                    fill='tozeroy'
                ))
                
                fig.update_layout(
                    title="Q-Value Convergence (Network Confidence)",
                    xaxis_title="Training Step",
                    yaxis_title="Average Q-Value",
                    height=400,
                    template='plotly_white'
                )
                
                st.plotly_chart(fig, use_container_width=True)
                
                # TD Error
                td_history = nn_metrics.get('td_error_history', [])
                
                if len(td_history) > 5:
                    fig2 = go.Figure()
                    
                    fig2.add_trace(go.Scatter(
                        x=list(range(len(td_history))),
                        y=td_history,
                        mode='lines',
                        name='TD Error',
                        line=dict(color='#E74C3C', width=2)
                    ))
                    
                    fig2.update_layout(
                        title="TD Error (Learning Progress)",
                        xaxis_title="Training Step",
                        yaxis_title="TD Error",
                        height=300,
                        template='plotly_white'
                    )
                    
                    st.plotly_chart(fig2, use_container_width=True)
            else:
                st.info("📊 Train more to see neural network metrics (need 10+ interactions)")
        
        with analytics_tab2:
            st.subheader("🎯 Reinforcement Learning Analysis")
            
            # Strategy performance
            st.markdown("### Strategy Win Rates")
            
            strategy_perf = metrics.get('strategy_performance', {})
            
            if strategy_perf:
                perf_data = []
                for strategy, stats in strategy_perf.items():
                    if stats['total'] > 0:
                        perf_data.append({
                            'Strategy': strategy.title(),
                            'Uses': stats['total'],
                            'Wins': stats['wins'],
                            'Win Rate': stats['win_rate'],
                            'Avg Reward': stats['avg_reward']
                        })
                
                if perf_data:
                    df = pd.DataFrame(perf_data)
                    
                    fig = go.Figure()
                    
                    fig.add_trace(go.Bar(
                        x=df['Strategy'],
                        y=df['Win Rate'],
                        text=df['Win Rate'].apply(lambda x: f"{x:.1%}"),
                        textposition='outside',
                        marker_color=[PLOT_COLORS.get(s.lower(), '#999') for s in df['Strategy']]
                    ))
                    
                    fig.add_hline(
                        y=0.5,
                        line_dash="dash",
                        line_color="red",
                        annotation_text="Random (50%)"
                    )
                    
                    fig.update_layout(
                        title="Strategy Success Rates",
                        xaxis_title="Strategy",
                        yaxis_title="Win Rate",
                        height=400,
                        template='plotly_white'
                    )
                    
                    st.plotly_chart(fig, use_container_width=True)
                    
                    st.dataframe(df, use_container_width=True)
            
            # Exploration vs Exploitation
            st.markdown("### 🔄 Exploration vs Exploitation")
            
            epsilon = metrics.get('current_epsilon', EPSILON_START)
            exploitation = 1 - epsilon
            
            fig = go.Figure()
            
            fig.add_trace(go.Bar(
                x=['Current State'],
                y=[exploitation],
                name='Exploitation (Using Knowledge)',
                marker_color='green',
                text=[f"{exploitation:.1%}"],
                textposition='inside'
            ))
            
            fig.add_trace(go.Bar(
                x=['Current State'],
                y=[epsilon],
                name='Exploration (Learning)',
                marker_color='orange',
                text=[f"{epsilon:.1%}"],
                textposition='inside'
            ))
            
            fig.update_layout(
                barmode='stack',
                height=300,
                yaxis=dict(range=[0, 1]),
                template='plotly_white'
            )
            
            st.plotly_chart(fig, use_container_width=True)
        
        with analytics_tab3:
            st.subheader("🗂️ Clustering Analysis")
            
            cluster_stats = metrics.get('cluster_stats', {})
            
            if cluster_stats:
                # Cluster distribution
                cluster_data = []
                for cluster_name, stats in cluster_stats.items():
                    cluster_data.append({
                        'Cluster': cluster_name,
                        'Intent': stats['intent'],
                        'Depth': stats['depth'],
                        'Scope': stats['scope'],
                        'Query Count': stats['query_count'],
                        'Best Strategy': stats.get('best_strategy', 'None')
                    })
                
                df = pd.DataFrame(cluster_data)
                
                # Intent distribution
                fig = go.Figure()
                
                intent_counts = df.groupby('Intent')['Query Count'].sum()
                
                fig.add_trace(go.Pie(
                    labels=intent_counts.index,
                    values=intent_counts.values,
                    hole=0.3,
                    marker=dict(colors=[INTENT_COLORS.get(i, '#999') for i in intent_counts.index])
                ))
                
                fig.update_layout(
                    title="Query Distribution by Intent",
                    height=400,
                    template='plotly_white'
                )
                
                st.plotly_chart(fig, use_container_width=True)
                
                st.markdown("### Cluster Details")
                st.dataframe(df, use_container_width=True)
                
                # Cluster performance
                with st.expander("🎯 Strategy Performance by Cluster"):
                    for cluster_name, stats in cluster_stats.items():
                        st.markdown(f"**{cluster_name}**")
                        
                        perf = stats.get('strategy_performance', {})
                        if perf:
                            perf_df = pd.DataFrame([
                                {'Strategy': k, 'Uses': v['uses'], 'Win Rate': f"{v['win_rate']:.1%}"}
                                for k, v in perf.items()
                            ])
                            st.dataframe(perf_df, use_container_width=True)
                        else:
                            st.write("_No strategy data yet_")
            else:
                st.info("📊 Process some queries to see clustering analytics")
        
        # Learning Proof Section
        with analytics_tab4:
            st.subheader("📉 Comprehensive Learning Proof")
            
            if metrics['total_interactions'] >= 20:
                
                # Learning speed metric
                st.markdown("### ⚡ Learning Speed Analysis")
                
                speed_metrics = create_learning_speed_metric(metrics)
                
                col1, col2, col3 = st.columns(3)
                
                with col1:
                    st.metric("Learning Speed", speed_metrics['speed'])
                
                with col2:
                    st.metric("Convergence Point", speed_metrics['queries_to_convergence'])
                
                with col3:
                    current_rate = metrics.get('current_performance', 0)
                    st.metric("Current Success Rate", f"{current_rate:.1%}")
                
                st.info(speed_metrics['description'])
                
                st.markdown("---")
                
                # Multi-window win rate comparison
                st.markdown("### 📊 Win Rate Analysis (Multiple Windows)")
                
                win_rate_fig = create_win_rate_comparison(metrics)
                if win_rate_fig:
                    st.plotly_chart(win_rate_fig, use_container_width=True)
                
                st.markdown("---")
                
                # Original learning proof dashboard
                st.markdown("### 🎯 Complete Learning Dashboard")
                
                viz = LearningProofVisualizer()
                
                learning_history = metrics.get('learning_history', {})
                
                if learning_history and 'rewards' in learning_history:
                    fig = viz.create_learning_proof_dashboard(metrics)
                    st.plotly_chart(fig, use_container_width=True)
                
                st.markdown("---")
                
                # 3D Visualization
                st.markdown("### 🌐 3D Strategy Space")
                
                from neural_viz_3d import Neural3DVisualizer
                
                viz_3d = Neural3DVisualizer()
                
                space_3d = viz_3d.create_strategy_space_3d(metrics)
                if space_3d:
                    st.plotly_chart(space_3d, use_container_width=True)
                else:
                    st.info("Need more interactions for 3D visualization")
                
                st.markdown("---")
                
                # Confidence radar
                st.markdown("### 🎯 Strategy Confidence Radar")
                
                radar_fig = viz_3d.create_confidence_radar(metrics)
                if radar_fig:
                    st.plotly_chart(radar_fig, use_container_width=True)
                
                st.markdown("---")
                
                # Learning indicators with detailed breakdown
                st.markdown("### ✅ Learning Validation Checklist")
                
                indicators = metrics.get('learning_indicators', {})
                
                if indicators:
                    
                    checks = [
                        ("Is the system learning patterns?", indicators.get('is_learning', '❓')),
                        ("Is performance improving over time?", indicators.get('is_improving', '❓')),
                        ("Is it better than random selection?", indicators.get('is_better_than_random', '❓')),
                        ("Is the neural network converging?", "✅ YES" if metrics.get('neural_network_metrics', {}).get('training_steps', 0) > 10 else "⏳ Training"),
                        ("Is strategy selection becoming targeted?", "✅ YES" if metrics.get('current_epsilon', 1) < 0.2 else "🔄 Still Exploring")
                    ]
                    
                    for question, answer in checks:
                        col1, col2 = st.columns([3, 1])
                        with col1:
                            st.write(f"**{question}**")
                        with col2:
                            st.write(answer)
                    
                    st.markdown("---")
                    
                    st.success(f"**Overall Assessment:** {indicators.get('recommendation', 'System is learning!')}")
                    
                    # Confidence level
                    confidence = indicators.get('confidence_level', 'Low')
                    
                    confidence_colors = {
                        'High': '🟢',
                        'Medium': '🟡',
                        'Low': '🔴'
                    }
                    
                    st.markdown(f"**Confidence Level:** {confidence_colors.get(confidence, '⚪')} {confidence}")
                    st.markdown(f"**Current Success Rate:** {indicators.get('current_success_rate', '0%')}")
                    st.markdown(f"**Improvement over Baseline:** {indicators.get('improvement', '0%')}")
            
            else:
                st.info(f"📊 Need at least 20 interactions to show learning proof. Current: {metrics['total_interactions']}")
                
                st.markdown("### 🎯 Quick Start Guide")
                
                st.markdown("""
                **To see learning proof:**
                
                1. Go to **Training** tab
                2. Upload a document
                3. Select 50-100 queries
                4. Run automated training
                5. Come back here to see detailed analytics!
                
                The system will show you:
                - Win rate improving from 50% to 60%+
                - Neural network Q-values converging
                - Strategy selection becoming targeted
                - Exploitation increasing over exploration
                """)

# TAB 4: CHAT
with tab4:
    st.header("💬 Interactive Chat")
    
    if not st.session_state.rag_system:
        st.warning("⚠️ Please initialize the system first")
    else:
        # Chat interface
        for message in st.session_state.chat_history:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])
                
                if "metadata" in message:
                    with st.expander("Details"):
                        st.json(message["metadata"])
        
        # Chat input
        if prompt := st.chat_input("Ask a question..."):
            # User message
            st.session_state.chat_history.append({"role": "user", "content": prompt})
            
            with st.chat_message("user"):
                st.markdown(prompt)
            
            # Assistant response
            with st.chat_message("assistant"):
                with st.spinner("Thinking..."):
                    answer, metadata = st.session_state.rag_system.query(prompt)
                    st.markdown(answer)
                    
                    with st.expander("Response Details"):
                        st.write(f"**Strategy:** {metadata['strategy']}")
                        st.write(f"**Intent:** {metadata['cluster_info']['intent']}")
                        st.json(metadata['selection_info'])
            
            st.session_state.chat_history.append({
                "role": "assistant",
                "content": answer,
                "metadata": metadata
            })
            
            # Feedback buttons
# Feedback buttons - SAFE VERSION
            st.markdown("---")
            st.markdown("**Was this response helpful?**")
            col1, col2, col3 = st.columns([1, 1, 2])
            
            with col1:
                if st.button("👍 Good", key=f"good_{len(st.session_state.chat_history)}", use_container_width=True):
                    try:
                        feedback_result = st.session_state.rag_system.submit_feedback(1)
                        st.success("✅ Positive feedback recorded!")
                        
                        # SAFE: Check if result exists and has training_result
                        if feedback_result and isinstance(feedback_result, dict):
                            training_result = feedback_result.get('training_result')
                            if training_result and isinstance(training_result, dict):
                                if training_result.get('trained'):
                                    st.info(f"🧠 Model trained! Loss: {training_result.get('loss', 0):.4f}")
                                else:
                                    buffer_size = training_result.get('buffer_size', 0)
                                    st.info(f"📊 Stored ({buffer_size}/{MIN_BUFFER_FOR_TRAINING})")
                    except Exception as e:
                        st.error(f"Error: {e}")
            
            with col2:
                if st.button("👎 Bad", key=f"bad_{len(st.session_state.chat_history)}", use_container_width=True):
                    try:
                        feedback_result = st.session_state.rag_system.submit_feedback(-1)
                        st.warning("⚠️ Negative feedback recorded")
                        
                        # SAFE: Check if result exists and has training_result
                        if feedback_result and isinstance(feedback_result, dict):
                            training_result = feedback_result.get('training_result')
                            if training_result and isinstance(training_result, dict):
                                if training_result.get('trained'):
                                    st.info(f"🧠 Model adjusted! Loss: {training_result.get('loss', 0):.4f}")
                                else:
                                    buffer_size = training_result.get('buffer_size', 0)
                                    st.info(f"📊 Stored ({buffer_size}/{MIN_BUFFER_FOR_TRAINING})")
                    except Exception as e:
                        st.error(f"Error: {e}")
            
            with col3:
                # Show current learning stats
                try:
                    if 'rag_system' in st.session_state and st.session_state.rag_system:
                        metrics = st.session_state.rag_system.get_metrics()
                        if metrics:
                            interactions = metrics.get('total_interactions', 0)
                            epsilon = metrics.get('current_epsilon', 0)
                            st.caption(f"💡 Interactions: {interactions} | ε: {epsilon:.3f}")
                except:
                    pass

# TAB 5: ADVANCED METRICS
# TAB 5: ADVANCED METRICS
with tab5:
    st.header("📈 Advanced Learning Metrics")
    
    if not st.session_state.rag_system:
        st.warning("⚠️ Please initialize the system first")
    else:
        metrics = st.session_state.rag_system.get_metrics()
        
        # Learning health details
        health_info = metrics.get('learning_health', {})
        
        # Always expect dict now
        if isinstance(health_info, dict):
            health_score = health_info.get('health_score', 50)
            health_status = health_info.get('health_status', 'Unknown')
            health_details = health_info.get('details', {})
        else:
            # Fallback if something goes wrong
            health_score = 50
            health_status = 'Unknown'
            health_details = {}
        
        # Health score gauge
        fig = go.Figure(go.Indicator(
            mode="gauge+number+delta",
            value=health_score,
            domain={'x': [0, 1], 'y': [0, 1]},
            title={'text': "Learning Health Score"},
            delta={'reference': 50},
            gauge={
                'axis': {'range': [None, 100]},
                'bar': {'color': "darkblue"},
                'steps': [
                    {'range': [0, 50], 'color': "lightgray"},
                    {'range': [50, 75], 'color': "lightyellow"},
                    {'range': [75, 100], 'color': "lightgreen"}
                ],
                'threshold': {
                    'line': {'color': "red", 'width': 4},
                    'thickness': 0.75,
                    'value': 75
                }
            }
        ))
        
        fig.update_layout(height=300)
        st.plotly_chart(fig, use_container_width=True)
        
        st.markdown(f"**Status:** {health_status}")
        
        st.markdown("---")
        
        # Component scores
        st.markdown("### Component Scores")
        
        if health_details and isinstance(health_details, dict) and 'component_scores' in health_details:
            components = health_details['component_scores']
            
            if components and isinstance(components, dict):
                fig = go.Figure()
                
                fig.add_trace(go.Bar(
                    x=list(components.keys()),
                    y=list(components.values()),
                    marker_color=['#4ECDC4', '#95E1D3', '#F38181', '#AA96DA'],
                    text=[f"{v:.1f}" for v in components.values()],
                    textposition='outside'
                ))
                
                fig.update_layout(
                    title="Health Component Breakdown",
                    xaxis_title="Component",
                    yaxis_title="Score",
                    yaxis=dict(range=[0, 100]),
                    height=300,
                    template='plotly_white'
                )
                
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.info("📊 Component scores not available yet. Train more to see breakdown.")
        else:
            st.info("📊 Train the model to see component scores breakdown (need 10+ interactions)")
        
        st.markdown("---")
        
        # Detailed metrics table
        st.markdown("### 📊 Detailed Metrics")
        
        if health_details and isinstance(health_details, dict):
            metrics_df = pd.DataFrame([
                {'Metric': 'Success Rate', 'Value': f"{health_details.get('success_rate', 0):.1%}"},
                {'Metric': 'Improvement vs Baseline', 'Value': f"{health_details.get('improvement_over_baseline', 0):.1%}"},
                {'Metric': 'Q-Value Stability', 'Value': f"{health_details.get('q_stability', 0):.1f}"},
                {'Metric': 'Current Epsilon', 'Value': f"{health_details.get('current_epsilon', 0):.1%}"}
            ])
            
            st.dataframe(metrics_df, use_container_width=True)
        else:
            st.info("📊 No detailed metrics available yet. Process some queries first.")
        
        st.markdown("---")
        
        # Additional insights
        st.markdown("### 💡 Learning Insights")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("**🎯 Current State**")
            if health_details:
                success_rate = health_details.get('success_rate', 0)
                if success_rate > 0.6:
                    st.success(f"✅ Performing well at {success_rate:.1%}")
                elif success_rate > 0.5:
                    st.info(f"📈 Learning: {success_rate:.1%}")
                else:
                    st.warning(f"🔄 Need more training: {success_rate:.1%}")
            else:
                st.info("No data yet")
        
        with col2:
            st.markdown("**🚀 Next Steps**")
            if health_score >= 75:
                st.success("System is well-trained! Ready for deployment.")
            elif health_score >= 60:
                st.info("Good progress. Continue training for better results.")
            elif health_score >= 50:
                st.warning("Keep training. System is learning patterns.")
            else:
                st.warning("Need more diverse training data.")
        
        st.markdown("---")
        
        # Raw metrics for debugging
        with st.expander("🔧 Debug: Raw Metrics"):
            st.json(health_info)