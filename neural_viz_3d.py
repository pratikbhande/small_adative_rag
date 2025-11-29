# neural_viz_3d.py
"""3D Visualization of Neural Network Learning"""

import plotly.graph_objects as go
from plotly.subplots import make_subplots
import numpy as np
from typing import Dict, List
from config import STRATEGIES, PLOT_COLORS


class Neural3DVisualizer:
    """3D visualizations for neural network decision  space"""
    
    @staticmethod
    def create_strategy_space_3d(metrics: Dict) -> go.Figure:
        """
        Create 3D visualization of strategy selection space
        Shows how neural network learns to separate strategies
        """
        
        learning_history = metrics.get('learning_history', {})
        
        if not learning_history or 'strategies' not in learning_history:
            return None
        
        strategies = learning_history['strategies']
        rewards = learning_history['rewards']
        
        if len(strategies) < 20:
            return None
        
        # Create 3D scatter based on performance
        fig = go.Figure()
        
        strategy_colors = {
            'concise': '#FF6B6B',
            'detailed': '#4ECDC4',
            'structured': '#45B7D1',
            'example_driven': '#FFA07A',
            'analytical': '#98D8C8'
        }
        
        # Calculate cumulative performance for each strategy
        strategy_data = {s: {'x': [], 'y': [], 'z': [], 'colors': []} for s in STRATEGIES}
        
        cumulative_rewards = {}
        for s in STRATEGIES:
            cumulative_rewards[s] = 0
        
        time_steps = []
        for i, (strategy, reward) in enumerate(zip(strategies, rewards)):
            cumulative_rewards[strategy] += reward
            
            # X: time step, Y: cumulative reward, Z: current reward
            strategy_data[strategy]['x'].append(i)
            strategy_data[strategy]['y'].append(cumulative_rewards[strategy])
            strategy_data[strategy]['z'].append(reward)
            strategy_data[strategy]['colors'].append(strategy_colors.get(strategy, '#999'))
        
        # Add traces for each strategy
        for strategy in STRATEGIES:
            data = strategy_data[strategy]
            
            if len(data['x']) > 0:
                fig.add_trace(go.Scatter3d(
                    x=data['x'],
                    y=data['y'],
                    z=data['z'],
                    mode='markers',
                    name=strategy.title(),
                    marker=dict(
                        size=6,
                        color=strategy_colors.get(strategy, '#999'),
                        symbol='circle',
                        line=dict(color='white', width=0.5)
                    ),
                    text=[f"Step {x}<br>Reward: {z}<br>Cumulative: {y:.1f}" 
                          for x, y, z in zip(data['x'], data['y'], data['z'])],
                    hoverinfo='text'
                ))
        
        fig.update_layout(
            title="3D Strategy Learning Space",
            scene=dict(
                xaxis_title="Time Step",
                yaxis_title="Cumulative Reward",
                zaxis_title="Current Reward",
                camera=dict(
                    eye=dict(x=1.5, y=1.5, z=1.3)
                )
            ),
            height=600,
            template='plotly_dark'
        )
        
        return fig
    
    @staticmethod
    def create_q_value_heatmap(metrics: Dict) -> go.Figure:
        """Create heatmap of Q-values over time"""
        
        nn_metrics = metrics.get('neural_network_metrics', {})
        
        # This is placeholder - you'd need to store Q-values per strategy over time
        # For now, create visualization based on strategy performance
        
        strategy_perf = metrics.get('strategy_performance', {})
        
        if not strategy_perf:
            return None
        
        strategies = list(strategy_perf.keys())
        
        # Create mock Q-value evolution
        steps = 20
        q_values = []
        
        for i in range(steps):
            step_q = []
            for strategy in strategies:
                perf = strategy_perf[strategy]
                if perf['total'] > 0:
                    # Simulate Q-value based on win rate
                    base_q = perf['win_rate'] - 0.5
                    noise = np.random.normal(0, 0.1)
                    q = base_q + noise * (1 - i/steps)  # Noise decreases over time
                    step_q.append(q)
                else:
                    step_q.append(0)
            q_values.append(step_q)
        
        fig = go.Figure(data=go.Heatmap(
            z=q_values,
            x=[s.title() for s in strategies],
            y=list(range(steps)),
            colorscale='RdYlGn',
            zmid=0,
            text=[[f"{val:.2f}" for val in row] for row in q_values],
            texttemplate="%{text}",
            textfont={"size": 10},
            colorbar=dict(title="Q-Value")
        ))
        
        fig.update_layout(
            title="Q-Value Evolution Heatmap",
            xaxis_title="Strategy",
            yaxis_title="Training Step",
            height=500,
            template='plotly_white'
        )
        
        return fig
    
    @staticmethod
    def create_confidence_radar(metrics: Dict) -> go.Figure:
        """Create radar chart showing confidence across strategies"""
        
        strategy_perf = metrics.get('strategy_performance', {})
        
        if not strategy_perf:
            return None
        
        strategies = []
        win_rates = []
        usage_counts = []
        
        for strategy, perf in strategy_perf.items():
            if perf['total'] > 0:
                strategies.append(strategy.title())
                win_rates.append(perf['win_rate'])
                # Normalize usage by max
                usage_counts.append(perf['total'])
        
        if not strategies:
            return None
        
        # Normalize usage
        max_usage = max(usage_counts) if usage_counts else 1
        normalized_usage = [u / max_usage for u in usage_counts]
        
        fig = go.Figure()
        
        # Win rate trace
        fig.add_trace(go.Scatterpolar(
            r=win_rates + [win_rates[0]],  # Close the loop
            theta=strategies + [strategies[0]],
            fill='toself',
            name='Win Rate',
            line_color='#4ECDC4',
            fillcolor='rgba(78, 205, 196, 0.3)'
        ))
        
        # Usage trace
        fig.add_trace(go.Scatterpolar(
            r=normalized_usage + [normalized_usage[0]],
            theta=strategies + [strategies[0]],
            fill='toself',
            name='Usage (Normalized)',
            line_color='#FF6B6B',
            fillcolor='rgba(255, 107, 107, 0.3)'
        ))
        
        fig.update_layout(
            polar=dict(
                radialaxis=dict(
                    visible=True,
                    range=[0, 1]
                )
            ),
            showlegend=True,
            title="Strategy Performance Radar",
            height=500,
            template='plotly_white'
        )
        
        return fig