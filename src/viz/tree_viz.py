import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle, FancyBboxPatch

def plot_custom_tree(dt_model, feature_names=None, max_depth=3, filename=None, show=True):
    """
    Visualizes a custom DecisionTreeCART (Node-based) using Matplotlib.
    
    Args:
        dt_model: The trained DecisionTreeCART instance.
        feature_names: List of feature names matching X columns.
        max_depth: Depth limit for visualization (Top-N levels).
        filename: If provided, saves the figure.
        show: Whether to show the plot.
    """
    if dt_model.root is None:
        print("Model is empty.")
        return

    fig, ax = plt.subplots(figsize=(12, 6))
    ax.set_axis_off()
    
    def get_width(node, depth):
        if node is None or node.left is None or (max_depth is not None and depth >= max_depth):
            return 1
        return get_width(node.left, depth + 1) + get_width(node.right, depth + 1)

    total_width = get_width(dt_model.root, 0)
    
    def draw_node(node, x, y, width, depth, parent_x=None, parent_y=None, label_from_parent=""):
        if node is None:
            return
        box_style = dict(boxstyle="round,pad=0.3", fc="white", ec="black", lw=1)
        
        if node.feature is not None:
            fname = feature_names[node.feature] if feature_names else f"feat_{node.feature}"
            if node.is_cat:
                 text = f"{fname}\n== {node.threshold}"
            else:
                 text = f"{fname}\n<= {node.threshold:.3f}"
        else:
            # Leaf
            text = f"Pred:\n{node.value}"
            box_style['fc'] = '#e0f7fa'
        if parent_x is not None:
            ax.plot([parent_x, x], [parent_y, y + 0.05], 'k-', lw=1, zorder=0)
            mid_x = (parent_x + x) / 2
            mid_y = (parent_y + y) / 2
            ax.text(mid_x, mid_y, label_from_parent, fontsize=8, ha='center', va='center', 
                    bbox=dict(boxstyle="square,pad=0.1", fc="white", ec="none", alpha=0.8))


        if max_depth is not None and depth > max_depth:
            ax.text(x, y, "...", ha="center", va="center", 
                    bbox=dict(boxstyle="circle", fc="gray", ec="black"))
            return

        ax.text(x, y, text, ha="center", va="center", fontsize=9, bbox=box_style, zorder=10)
        if node.left:
            
            w_left = get_width(node.left, depth + 1)
            w_right = get_width(node.right, depth + 1)
            total_w = w_left + w_right
            pass
    
    def recursive_draw(node, x, y, dx, depth):
        if node is None: return
        
        if max_depth is not None and depth >= max_depth:
             # Indicate subtree
             ax.text(x, y, "...", ha="center", va="center", fontsize=10, 
                     bbox=dict(boxstyle="circle,pad=0.3", fc="#eeeeee", ec="grey"))
             return

        # Draw Node
        if node.feature is not None:
            # Decision
            fname = feature_names[node.feature] if feature_names else f"X[{node.feature}]"
            op = "==" if node.is_cat else "<="
            val = f"{node.threshold}" if isinstance(node.threshold, str) else f"{node.threshold:.2f}"
            label = f"{fname}\n{op} {val}"
            bg = "white"
        else:
            # Leaf
            label = f"Class:\n{node.value}"
            bg = "#lightgreen"
        
        ax.text(x, y, label, ha="center", va="center", fontsize=8, 
                bbox=dict(boxstyle="round", fc=bg, ec="black"))

        if node.left:
            pass
        
    def draw_structure(node, x, y, dx, dy, depth):
        if max_depth is not None and depth > max_depth:
            return

        if node.feature is not None:
            fname = feature_names[node.feature] if feature_names else f"X[{node.feature}]"
            op = "=" if node.is_cat else "<="
            val_str = f"{node.threshold:.3f}" if isinstance(node.threshold, float) else str(node.threshold)
            line1 = f"{fname} {op} {val_str}\n"
        else:
            line1 = "" 
        imp_name = "mse" if getattr(dt_model, 'regression', False) else "gini"
        if hasattr(node, 'impurity'):
            line2 = f"{imp_name} = {node.impurity:.3f}\n"
        else:
            line2 = ""
        
        if hasattr(node, 'samples'):
            line3 = f"samples = {node.samples}\n"
        else:
             line3 = ""
        line4 = ""
        if hasattr(node, 'value_counts') and node.value_counts is not None:
            if isinstance(node.value_counts, (list, np.ndarray)):
                vals = "[" + ", ".join([f"{v:.0f}" for v in node.value_counts]) + "]"
            else:
                vals = str(node.value_counts)
            line4 = f"value = {vals}\n"
        
        # class (prediction)
        try:
            line5 = f"class = {node.value}"
        except:
            line5 = "class = N/A"

        txt = line1 + line2 + line3 + line4 + line5
        
        if node.feature is None:
             fc = '#e5f5e0' # Light green
        else:
             fc = '#ffffff' # White
             
        # Draw Box
        ax.text(x, y, txt, ha='center', va='center', fontsize=6,
                bbox=dict(facecolor=fc, edgecolor='black', boxstyle='round,pad=0.2'))
        
        if node.left and (max_depth is None or depth < max_depth):
            # Left
            lx = x - dx
            ly = y - dy
            ax.plot([x, lx], [y-0.07, ly+0.07], 'k-', lw=0.5) # Adjust overlap
            draw_structure(node.left, lx, ly, dx/2, dy, depth+1)
            
            # Right
            if node.right:
                rx = x + dx
                ry = y - dy
                ax.plot([x, rx], [y-0.07, ry+0.07], 'k-', lw=0.5)
                draw_structure(node.right, rx, ry, dx/2, dy, depth+1)

    draw_structure(dt_model.root, 0.5, 1.0, 0.25, 0.15, 0)
    
    ax.set_ylim(1 - (max_depth+1)*0.15 - 0.1, 1.05)
    ax.set_xlim(0, 1)
    plt.title(f"Custom CART (Top {max_depth} Levels)")
    
    if filename:
        plt.savefig(filename, dpi=150, bbox_inches='tight')
        print(f"Tree visualization saved to {filename}")
    
    if show:
        plt.show()

if __name__ == "__main__":
    pass
