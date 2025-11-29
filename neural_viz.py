# neural_viz.py
"""Comprehensive visualization for Neural Network and RL learning"""

import plotly.graph_objects as go
from plotly.subplots import make_subplots
import numpy as np
from typing import List, Dict
from config import STRATEGIES, PLOT_COLORS, INTENT_COLORS


class NeuralNetworkVisualizer:
    """Visualizations proving NN and RL are learning"""
    
    def plot_q_value_evolution(self, q_history: List[float]) -> go.Figure:
        """Q-value evolution over training steps"""
        
        
        fig = go.Figure()
        
        fig.add_trace(go.Scatter(
            x=list(range(len(q_history))),
            y=q_history,
            mode='lines',
            name='Avg Q-Value',
            line=dict(color='#9B59B6', width=2),
            fill='tozeroy',
            fillcolor='rgba(155, 89, 182, 0.2)'
        ))
        
        # Add trend line
        if len(q_history) > 10:
            x = np.array(range(len(q_history)))
            y = np.array(q_history)
            z = np.polyfit(x, y, 1)
            p = np.poly1d(z)
            
            fig.add_trace(go.Scatter(
                x=list(range(len(q_history))),
                y=p(x),
                mode='lines',
                name='Trend',
                line=dict(color='yellow', width=2, dash='dash')
            ))
        
        fig.update_layout(
            title="Q-Value Evolution",
            xaxis_title="Training Step",
            yaxis_title="Average Q-Value",
            template='plotly_white',
            height=400
        )
        
        return fig
    
    def plot_training_loss(self, loss_history: List[float]) -> go.Figure:
        """Training loss over time"""
        
        fig = go.Figure()
        
        fig.add_trace(go.Scatter(
            x=list(range(len(loss_history))),
            y=loss_history,
            mode='lines',
            name='Loss',
            line=dict(color='#E74C3C', width=2)
        ))
        
        # Moving average
        if len(loss_history) > 10:
            window = 10
            ma = np.convolve(loss_history, np.ones(window)/window, mode='valid')
            
            fig.add_trace(go.Scatter(
                x=list(range(window-1, len(loss_history))),
                y=ma,
                mode='lines',
                name=f'{window}-step MA',
                line=dict(color='#3498DB', width=2)
            ))
        
        fig.update_layout(
            title="Training Loss",
            xaxis_title="Training Step",
            yaxis_title="Loss",
            template='plotly_white',
            height=400
        )
        
        return fig
    
    def plot_td_error(self, td_history: List[float]) -> go.Figure:
        """TD error over time"""
        
        fig = go.Figure()
        
        fig.add_trace(go.Scatter(
            x=list(range(len(td_history))),
            y=td_history,
            mode='lines',
            name='TD Error',
            line=dict(color='#F39C12', width=2),
            fill='tozeroy',
            fillcolor='rgba(243, 156, 18, 0.2)'
        ))
        
        fig.update_layout(
            title="Temporal Difference Error",
            xaxis_title="Training Step",
            yaxis_title="TD Error",
            template='plotly_white',
            height=400
        )
        
        return fig
    
# In neural_viz.py, update the plot_decision_process method:

    def plot_decision_process(self, q_values: List, chosen_strategy: str) -> go.Figure:
        """Visualize decision process for a single query"""
        
        # Ensure q_values are floats
        try:
            q_values = [float(q) for q in q_values]
        except (ValueError, TypeError):
            # If conversion fails, use zeros
            q_values = [0.0] * len(STRATEGIES)
        
        colors = [PLOT_COLORS.get(s, '#999') for s in STRATEGIES]
        
        # Highlight chosen strategy
        for i, s in enumerate(STRATEGIES):
            if s == chosen_strategy:
                colors[i] = '#00FF00'  # Bright green
        
        fig = go.Figure(data=[
            go.Bar(
                x=STRATEGIES,
                y=q_values,
                marker_color=colors,
                text=[f"{q:.3f}" for q in q_values],
                textposition='outside'
            )
        ])
        
        fig.update_layout(
            title=f"Neural Network Decision (Chose: {chosen_strategy})",
            xaxis_title="Strategy",
            yaxis_title="Q-Value (Confidence)",
            template='plotly_white',
            height=400
        )
        
        return fig
    
    def plot_cumulative_rewards(self, rewards: List[float]) -> go.Figure:
        """Cumulative reward over time"""
        
        cumulative = np.cumsum(rewards)
        
        fig = go.Figure()
        
        fig.add_trace(go.Scatter(
            x=list(range(len(cumulative))),
            y=cumulative,
            mode='lines',
            name='Cumulative Reward',
            line=dict(color='#27AE60', width=3),
            fill='tozeroy',
            fillcolor='rgba(39, 174, 96, 0.2)'
        ))
        
        fig.update_layout(
            title="Cumulative Rewards Over Time",
            xaxis_title="Interaction",
            yaxis_title="Cumulative Reward",
            template='plotly_white',
            height=400
        )
        
        return fig
    
    def plot_win_rate_comparison(self, rewards: List[float]) -> go.Figure:
        """Win rate vs random baseline"""
        
        window_size = 20
        win_rates = []
        
        for i in range(window_size, len(rewards)):
            window = rewards[i-window_size:i]
            win_rate = sum(1 for r in window if r > 0) / len(window)
            win_rates.append(win_rate)
        
        x_axis = list(range(window_size, len(rewards)))
        
        fig = go.Figure()
        
        # Our system
        fig.add_trace(go.Scatter(
            x=x_axis,
            y=win_rates,
            mode='lines',
            name='Neural-RL System',
            line=dict(color='#3498DB', width=3),
            fill='tonexty'
        ))
        
        # Random baseline
        fig.add_trace(go.Scatter(
            x=x_axis,
            y=[0.5] * len(x_axis),
            mode='lines',
            name='Random Baseline (50%)',
            line=dict(color='red', width=2, dash='dash')
        ))
        
        # Add improvement annotation
        if len(win_rates) > 0:
            final_wr = win_rates[-1]
            improvement = (final_wr - 0.5) * 100
            
            fig.add_annotation(
                x=x_axis[-1],
                y=final_wr,
                text=f"{improvement:+.1f}%",
                showarrow=True,
                arrowhead=2,
                arrowcolor='green',
                font=dict(size=14, color='green')
            )
        
        fig.update_layout(
            title="Win Rate: Neural-RL vs Random Selection",
            xaxis_title="Query Number",
            yaxis_title="Win Rate (20-query rolling window)",
            yaxis_range=[0, 1],
            template='plotly_white',
            height=400
        )
        
        return fig
    
    def plot_exploration_exploitation(self, epsilons: List[float]) -> go.Figure:
        """Exploration vs exploitation over time"""
        
        exploitation = [1 - e for e in epsilons]
        
        fig = go.Figure()
        
        fig.add_trace(go.Scatter(
            x=list(range(len(exploitation))),
            y=exploitation,
            mode='lines',
            name='Exploitation (Using Learning)',
            stackgroup='one',
            fillcolor='rgba(39, 174, 96, 0.7)',
            line=dict(width=0)
        ))
        
        fig.add_trace(go.Scatter(
            x=list(range(len(epsilons))),
            y=epsilons,
            mode='lines',
            name='Exploration (Random)',
            stackgroup='one',
            fillcolor='rgba(230, 126, 34, 0.7)',
            line=dict(width=0)
        ))
        
        fig.update_layout(
            title="Exploration vs Exploitation Over Time",
            xaxis_title="Interaction",
            yaxis_title="Proportion",
            yaxis_range=[0, 1],
            template='plotly_white',
            height=400
        )
        
        return fig
    
    def plot_strategy_evolution(self, strategies: List[str]) -> go.Figure:
        """Strategy selection distribution over time"""
        
        window_size = 30
        strategy_evolution = {s: [] for s in STRATEGIES}
        
        for i in range(window_size, len(strategies), 5):
            window = strategies[i-window_size:i]
            total = len(window)
            for s in STRATEGIES:
                count = window.count(s)
                strategy_evolution[s].append(count / total)
        
        x_axis = list(range(window_size, len(strategies), 5))
        
        fig = go.Figure()
        
        for strategy in STRATEGIES:
            if len(strategy_evolution[strategy]) > 0:
                fig.add_trace(go.Scatter(
                    x=x_axis,
                    y=strategy_evolution[strategy],
                    mode='lines',
                    name=strategy.title(),
                    line=dict(width=2, color=PLOT_COLORS.get(strategy, '#999'))
                ))
        
        # Random baseline
        fig.add_trace(go.Scatter(
            x=x_axis,
            y=[0.2] * len(x_axis),
            mode='lines',
            name='Random (20%)',
            line=dict(color='red', width=1, dash='dot')
        ))
        
        fig.update_layout(
            title="Strategy Selection Evolution",
            xaxis_title="Query Number",
            yaxis_title="Selection Frequency",
            yaxis_range=[0, 1],
            template='plotly_white',
            height=400
        )
        
        return fig
    
    def plot_intent_distribution(self, cluster_stats: Dict) -> go.Figure:
        """Distribution of query intents"""
        
        intent_counts = {}
        
        for cluster_data in cluster_stats.values():
            intent = cluster_data.get('intent', 'unknown')
            intent_counts[intent] = intent_counts.get(intent, 0) + cluster_data.get('query_count', 0)
        
        fig = go.Figure(data=[
            go.Pie(
                labels=list(intent_counts.keys()),
                values=list(intent_counts.values()),
                marker=dict(colors=[INTENT_COLORS.get(i, '#999') for i in intent_counts.keys()]),
                hole=0.4,
                textinfo='label+percent'
            )
        ])
        
        fig.update_layout(
            title="Query Intent Distribution",
            template='plotly_white',
            height=400
        )
        
        return fig
    
    def plot_depth_distribution(self, cluster_stats: Dict) -> go.Figure:
        """Distribution of query depths"""
        
        depth_counts = {'surface': 0, 'moderate': 0, 'comprehensive': 0}
        
        for cluster_data in cluster_stats.values():
            depth = cluster_data.get('depth', 'moderate')
            depth_counts[depth] += cluster_data.get('query_count', 0)
        
        fig = go.Figure(data=[
            go.Bar(
                x=list(depth_counts.keys()),
                y=list(depth_counts.values()),
                marker_color=['#95a5a6', '#3498db', '#e74c3c'],
                text=list(depth_counts.values()),
                textposition='outside'
            )
        ])
        
        fig.update_layout(
            title="Query Depth Distribution",
            xaxis_title="Depth Level",
            yaxis_title="Query Count",
            template='plotly_white',
            height=300
        )
        
        return fig
    
    def plot_scope_distribution(self, cluster_stats: Dict) -> go.Figure:
        """Distribution of query scopes"""
        
        scope_counts = {'specific': 0, 'broad': 0}
        
        for cluster_data in cluster_stats.values():
            scope = cluster_data.get('scope', 'specific')
            scope_counts[scope] += cluster_data.get('query_count', 0)
        
        fig = go.Figure(data=[
            go.Bar(
                x=list(scope_counts.keys()),
                y=list(scope_counts.values()),
                marker_color=['#2ecc71', '#f39c12'],
                text=list(scope_counts.values()),
                textposition='outside'
            )
        ])
        
        fig.update_layout(
            title="Query Scope Distribution",
            xaxis_title="Scope Type",
            yaxis_title="Query Count",
            template='plotly_white',
            height=300
        )
        
        return fig
    
    def plot_cluster_strategy_heatmap(self, cluster_stats: Dict) -> go.Figure:
        """Heatmap of cluster-strategy win rates"""
        
        # Get top 10 clusters
        sorted_clusters = sorted(
            cluster_stats.items(),
            key=lambda x: x[1]['query_count'],
            reverse=True
        )[:10]
        
        cluster_names = [c[0] for c in sorted_clusters]
        
        # Build matrix
        matrix = []
        
        for strategy in STRATEGIES:
            row = []
            for cluster_name, cluster_data in sorted_clusters:
                strategy_perf = cluster_data.get('strategy_performance', {})
                if strategy in strategy_perf:
                    win_rate = strategy_perf[strategy]['win_rate']
                    row.append(win_rate)
                else:
                    row.append(0)
            matrix.append(row)
        
        fig = go.Figure(data=go.Heatmap(
            z=matrix,
            x=cluster_names,
            y=[s.title() for s in STRATEGIES],
            colorscale='YlOrRd',
            text=[[f"{val:.0%}" if val > 0 else "" for val in row] for row in matrix],
            texttemplate="%{text}",
            textfont={"size": 10},
            colorbar=dict(title="Win Rate")
        ))
        
        fig.update_layout(
            title="Strategy Win Rates by Cluster",
            xaxis_title="Cluster",
            yaxis_title="Strategy",
            template='plotly_white',
            height=500
        )
        
        return fig
    
    def plot_strategy_performance(self, strategy_perf: Dict) -> go.Figure:
        """Bar chart of strategy performance"""
        
        strategies = list(strategy_perf.keys())
        win_rates = [strategy_perf[s]['win_rate'] for s in strategies]
        
        fig = go.Figure(data=[
            go.Bar(
                x=strategies,
                y=win_rates,
                marker_color=[PLOT_COLORS.get(s, '#999') for s in strategies],
                text=[f"{wr:.1%}" for wr in win_rates],
                textposition='outside'
            )
        ])
        
        fig.update_layout(
            title="Strategy Win Rates",
            xaxis_title="Strategy",
            yaxis_title="Win Rate",
            yaxis_range=[0, 1],
            template='plotly_white',
            height=400
        )
        
        return fig
    
    @staticmethod
    def create_decision_explanation_viz(decision_explanation: Dict) -> str:
        """Create HTML explanation of decision"""
        
        method = decision_explanation['method']
        confidence = decision_explanation['confidence']
        reason = decision_explanation['reason']
        learning_applied = decision_explanation['learning_applied']
        
        # Color coding
        if confidence == 'high':
            color = '#d4edda'
            border = '#28a745'
        elif confidence == 'medium':
            color = '#fff3cd'
            border = '#ffc107'
        else:
            color = '#f8d7da'
            border = '#dc3545'
        
        learning_badge = "✅ Learning Applied" if learning_applied else "🔍 Exploring"
        
        html = f"""
        <div style="background-color: {color}; padding: 15px; border-radius: 8px; border-left: 5px solid {border}; margin: 10px 0;">
            <p style="margin: 0; font-size: 16px;"><strong>{reason}</strong></p>
            <p style="margin: 5px 0 0 0; font-size: 14px; color: #666;">{learning_badge}</p>
        </div>
        """
        
        return html
    
    @staticmethod
    def create_checkpoint_learning_curve(checkpoint_data: Dict) -> go.Figure:
        """
        Create learning curve across checkpoints showing model improvement
        """
        
        checkpoints = checkpoint_data.get('checkpoints', [])
        
        if len(checkpoints) < 2:
            return None
        
        fig = go.Figure()
        
        queries = [cp['queries_processed'] for cp in checkpoints]
        accuracy = [cp['accuracy'] for cp in checkpoints]
        strict_accuracy = [cp['strict_accuracy'] for cp in checkpoints]
        epsilon = [cp['epsilon'] for cp in checkpoints]
        nn_loss = [cp['neural_network']['recent_loss'] for cp in checkpoints]
        
        # Accuracy curve
        fig.add_trace(go.Scatter(
            x=queries,
            y=accuracy,
            mode='lines+markers',
            name='Overall Accuracy',
            line=dict(color='#4ECDC4', width=3),
            marker=dict(size=10, symbol='circle'),
            text=[f"{a:.1%}" for a in accuracy],
            textposition='top center',
            hovertemplate='<b>Queries: %{x}</b><br>Accuracy: %{y:.1%}<extra></extra>'
        ))
        
        # Strict accuracy
        fig.add_trace(go.Scatter(
            x=queries,
            y=strict_accuracy,
            mode='lines+markers',
            name='Strict Accuracy',
            line=dict(color='#FF6B6B', width=2, dash='dash'),
            marker=dict(size=8, symbol='diamond')
        ))
        
        # Random baseline
        fig.add_trace(go.Scatter(
            x=queries,
            y=[0.5] * len(queries),
            mode='lines',
            name='Random Baseline (50%)',
            line=dict(color='gray', width=2, dash='dot')
        ))
        
        # Epsilon (secondary y-axis)
        fig.add_trace(go.Scatter(
            x=queries,
            y=epsilon,
            mode='lines',
            name='Exploration Rate (ε)',
            line=dict(color='orange', width=2),
            yaxis='y2'
        ))
        
        # Add annotations for improvement
        if len(accuracy) >= 2:
            improvement = (accuracy[-1] - accuracy[0]) * 100
            fig.add_annotation(
                x=queries[-1],
                y=accuracy[-1],
                text=f"+{improvement:.1f}% improvement",
                showarrow=True,
                arrowhead=2,
                arrowcolor='green',
                font=dict(size=14, color='green', family='Arial Black'),
                bgcolor='rgba(255,255,255,0.8)'
            )
        
        fig.update_layout(
            title="<b>🎯 Learning Curve Across Training Checkpoints</b>",
            xaxis_title="Number of Queries Processed",
            yaxis_title="Accuracy",
            yaxis2=dict(
                title="Exploration Rate",
                overlaying='y',
                side='right',
                range=[0, 1]
            ),
            height=500,
            template='plotly_white',
            hovermode='x unified',
            showlegend=True,
            legend=dict(
                orientation="h",
                yanchor="bottom",
                y=1.02,
                xanchor="right",
                x=1
            )
        )
        
        fig.update_yaxes(range=[0, 1], title_text="Accuracy")
        
        return fig