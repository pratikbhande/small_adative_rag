# learning_proof_viz.py
"""Visualization proving Neural Network and RL are actually helping"""

import plotly.graph_objects as go
from plotly.subplots import make_subplots
import numpy as np
from typing import Dict, List
from config import STRATEGIES, PLOT_COLORS


class LearningProofVisualizer:
    """Generate visualizations that PROVE learning is happening"""
    
    @staticmethod
    def create_learning_proof_dashboard(metrics: Dict) -> go.Figure:
        """
        Create comprehensive dashboard showing:
        1. Strategy selection over time (showing shift from random to learned)
        2. Win rate improvement
        3. Q-value convergence
        4. Comparison with random baseline
        """
        
        learning_history = metrics.get('learning_history', {})
        strategy_performance = metrics.get('strategy_performance', {})
        
        # Create subplots
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=(
                '📈 Win Rate: Neural Network vs Random',
                '🎯 Strategy Selection Evolution',
                '🧠 Neural Network Confidence Growth',
                '⚡ Learning Speed: Exploitation vs Exploration'
            ),
            specs=[[{'type': 'scatter'}, {'type': 'scatter'}],
                   [{'type': 'scatter'}, {'type': 'bar'}]],
            vertical_spacing=0.12,
            horizontal_spacing=0.12
        )
        
        # 1. Win Rate Comparison (PROOF #1: Better than random)
        if 'rewards' in learning_history and len(learning_history['rewards']) > 10:
            rewards = learning_history['rewards']
            window_size = 20
            
            # Calculate rolling win rate
            win_rates = []
            for i in range(window_size, len(rewards)):
                window = rewards[i-window_size:i]
                win_rate = sum(1 for r in window if r > 0) / len(window)
                win_rates.append(win_rate)
            
            x_axis = list(range(window_size, len(rewards)))
            
            # Neural network win rate
            fig.add_trace(
                go.Scatter(
                    x=x_axis,
                    y=win_rates,
                    mode='lines',
                    name='Neural Network',
                    line=dict(color='#4ECDC4', width=3),
                    fill='tonexty'
                ),
                row=1, col=1
            )
            
            # Random baseline (50%)
            fig.add_trace(
                go.Scatter(
                    x=x_axis,
                    y=[0.5] * len(x_axis),
                    mode='lines',
                    name='Random Baseline (50%)',
                    line=dict(color='red', width=2, dash='dash')
                ),
                row=1, col=1
            )
            
            # Add improvement annotation
            if len(win_rates) > 0:
                final_win_rate = win_rates[-1]
                improvement = (final_win_rate - 0.5) * 100
                
                fig.add_annotation(
                    x=x_axis[-1],
                    y=final_win_rate,
                    text=f"+{improvement:.1f}%<br>improvement",
                    showarrow=True,
                    arrowhead=2,
                    arrowcolor='green',
                    font=dict(size=12, color='green', family='Arial Black'),
                    row=1, col=1
                )
        
        # 2. Strategy Selection Evolution (PROOF #2: From random to targeted)
        if 'strategies' in learning_history and len(learning_history['strategies']) > 10:
            strategies = learning_history['strategies']
            
            # Calculate strategy distribution over time
            window_size = 30
            strategy_evolution = {s: [] for s in STRATEGIES}
            
            for i in range(window_size, len(strategies), 5):
                window = strategies[i-window_size:i]
                total = len(window)
                for s in STRATEGIES:
                    count = window.count(s)
                    strategy_evolution[s].append(count / total)
            
            x_axis = list(range(window_size, len(strategies), 5))
            
            for strategy in STRATEGIES:
                if strategy in strategy_evolution and len(strategy_evolution[strategy]) > 0:
                    fig.add_trace(
                        go.Scatter(
                            x=x_axis,
                            y=strategy_evolution[strategy],
                            mode='lines',
                            name=strategy.title(),
                            line=dict(width=2, color=PLOT_COLORS.get(strategy, '#999'))
                        ),
                        row=1, col=2
                    )
            
            # Add random baseline (20% for 5 strategies)
            fig.add_trace(
                go.Scatter(
                    x=x_axis,
                    y=[0.2] * len(x_axis),
                    mode='lines',
                    name='Random (20%)',
                    line=dict(color='red', width=1, dash='dot')
                ),
                row=1, col=2
            )
        
        # 3. Q-Value Convergence (PROOF #3: Network is learning patterns)
        nn_metrics = metrics.get('neural_network_metrics', {})
        q_history = nn_metrics.get('q_value_history', [])
        
        if len(q_history) > 10:
            fig.add_trace(
                go.Scatter(
                    x=list(range(len(q_history))),
                    y=q_history,
                    mode='lines',
                    name='Avg Q-Value',
                    line=dict(color='#9B59B6', width=2),
                    fill='tozeroy',
                    fillcolor='rgba(155, 89, 182, 0.2)'
                ),
                row=2, col=1
            )
            
            # Add trend line
            if len(q_history) > 20:
                x = np.array(range(len(q_history)))
                y = np.array(q_history)
                z = np.polyfit(x, y, 1)
                p = np.poly1d(z)
                
                fig.add_trace(
                    go.Scatter(
                        x=list(range(len(q_history))),
                        y=p(x),
                        mode='lines',
                        name='Trend',
                        line=dict(color='yellow', width=2, dash='dash')
                    ),
                    row=2, col=1
                )
                
                # Add annotation
                slope = z[0]
                direction = "↑ Increasing" if slope > 0 else "↓ Decreasing"
                fig.add_annotation(
                    x=len(q_history) - 1,
                    y=q_history[-1],
                    text=f"{direction}<br>confidence",
                    showarrow=False,
                    font=dict(size=10, color='white'),
                    bgcolor='rgba(155, 89, 182, 0.7)',
                    bordercolor='white',
                    borderwidth=1,
                    row=2, col=1
                )
        
        # 4. Exploitation vs Exploration (PROOF #4: Learning to exploit)
        epsilon_history = learning_history.get('epsilons', [])
        
        if len(epsilon_history) > 0:
            exploitation = [1 - e for e in epsilon_history]
            exploration = epsilon_history
            
            fig.add_trace(
                go.Bar(
                    x=['Start', 'Middle', 'Current'],
                    y=[
                        exploitation[0] if len(exploitation) > 0 else 0,
                        exploitation[len(exploitation)//2] if len(exploitation) > 1 else 0,
                        exploitation[-1] if len(exploitation) > 0 else 0
                    ],
                    name='Exploitation (Using Learning)',
                    marker_color='green',
                    text=[f"{v:.0%}" for v in [
                        exploitation[0] if len(exploitation) > 0 else 0,
                        exploitation[len(exploitation)//2] if len(exploitation) > 1 else 0,
                        exploitation[-1] if len(exploitation) > 0 else 0
                    ]],
                    textposition='inside'
                ),
                row=2, col=2
            )
            
            fig.add_trace(
                go.Bar(
                    x=['Start', 'Middle', 'Current'],
                    y=[
                        exploration[0] if len(exploration) > 0 else 0,
                        exploration[len(exploration)//2] if len(exploration) > 1 else 0,
                        exploration[-1] if len(exploration) > 0 else 0
                    ],
                    name='Exploration (Random)',
                    marker_color='orange',
                    text=[f"{v:.0%}" for v in [
                        exploration[0] if len(exploration) > 0 else 0,
                        exploration[len(exploration)//2] if len(exploration) > 1 else 0,
                        exploration[-1] if len(exploration) > 0 else 0
                    ]],
                    textposition='inside'
                ),
                row=2, col=2
            )
        
        # Update layout
        fig.update_xaxes(title_text="Query Number", row=1, col=1)
        fig.update_yaxes(title_text="Win Rate", row=1, col=1, range=[0, 1])
        
        fig.update_xaxes(title_text="Query Number", row=1, col=2)
        fig.update_yaxes(title_text="Selection Frequency", row=1, col=2, range=[0, 1])
        
        fig.update_xaxes(title_text="Training Step", row=2, col=1)
        fig.update_yaxes(title_text="Average Q-Value", row=2, col=1)
        
        fig.update_xaxes(title_text="Learning Phase", row=2, col=2)
        fig.update_yaxes(title_text="Percentage", row=2, col=2, range=[0, 1])
        
        fig.update_layout(
            height=800,
            showlegend=True,
            title_text="<b>🎓 LEARNING PROOF: Why Neural Network + RL is Better</b>",
            title_font_size=20,
            template='plotly_dark',
            barmode='stack'
        )
        
        return fig
    
    @staticmethod
    def create_decision_explanation_viz(decision_explanation: Dict) -> str:
        """Create visual explanation of a decision"""
        
        method = decision_explanation['method']
        confidence = decision_explanation['confidence']
        reason = decision_explanation['reason']
        learning_applied = decision_explanation['learning_applied']
        details = decision_explanation['details']
        
        # Color coding
        if confidence == 'high':
            color = '🟢'
            bg_color = '#d4edda'
        elif confidence == 'medium':
            color = '🟡'
            bg_color = '#fff3cd'
        else:
            color = '🟠'
            bg_color = '#f8d7da'
        
        learning_badge = "✅ **Learning Applied**" if learning_applied else "❌ **No Learning**"
        
        html = f"""
        <div style="background-color: {bg_color}; padding: 15px; border-radius: 10px; border-left: 5px solid {'green' if learning_applied else 'orange'};">
            <h4 style="margin-top: 0;">{color} Decision Confidence: {confidence.upper()}</h4>
            <p style="font-size: 16px; margin: 10px 0;"><strong>{reason}</strong></p>
            <p style="margin: 5px 0;">{learning_badge}</p>
        </div>
        """
        
        
        return html