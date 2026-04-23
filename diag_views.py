import os
import sys
# Make sure we can find 'scanner'
sys.path.append(os.getcwd())
try:
    from scanner import views
    print("Successfully imported views")
    print(f"Has edit_book: {hasattr(views, 'edit_book')}")
except Exception as e:
    print(f"Failed: {e}")
    import traceback
    traceback.print_exc()
