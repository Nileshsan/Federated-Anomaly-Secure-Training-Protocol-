"""Server startup script."""
import os
import sys
from pathlib import Path
import logging

# Add the parent directory to Python path
fl_system_dir = Path(__file__).parent.parent
sys.path.append(str(fl_system_dir))

def setup_server_environment():
    """Set up server environment before startup."""
    try:
        # Set up base experiment directory
        exp_base = os.path.join(fl_system_dir, 'experiments')
        if not os.path.exists(exp_base):
            os.makedirs(exp_base, exist_ok=True)
        
        # Configure root logger
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(levelname)s - [%(threadName)s] %(message)s'
        )
        logger = logging.getLogger('server')
        logger.info("Server environment initialized")
        return exp_base
    except Exception as e:
        print(f"Warning: Could not initialize server environment: {e}")
        return None

# Now import and run the server
if __name__ == "__main__":
    # Try to set up environment but continue even if it fails
    exp_base = setup_server_environment()
    from server.server_gui import main
    
    # Use the original server for now
    main(exp_base)