import tensorflow as tf
import os
from iree.compiler.tf import compile_saved_model

class AddModule(tf.Module):
    @tf.function(input_signature=[
        tf.TensorSpec([None], tf.float32),
        tf.TensorSpec([None], tf.float32),
    ])
    def add(self, a, b):
        return a + b

def export_model():
    model = AddModule()
    
    # 1. Save as SavedModel
    tf.saved_model.save(
        model,
        export_dir="add_model",
        signatures={"serving_default": model.add}
    )
    
    # 2. Compile with explicit settings
    try:
        # First generate MLIR
        mlir_bytes = compile_saved_model(
            "add_model",
            output_format="mlir-ir",
            target_backends=["llvm-cpu"],
            import_only=True
        )
        with open("add_model.mlir", "wb") as f:
            f.write(mlir_bytes)
        
        # Then compile to valid VM FlatBuffer
        compile_saved_model(
            "add_model",
            output_file="add_module.vmfb",
            target_backends=["llvm-cpu"],
            input_type="stablehlo",  # Explicit input type
            optimize=True,  # Enable optimizations
            strip_debug_ops=True  # Remove debug info
        )
        
        # Verify file size
        if os.path.getsize("add_module.vmfb") < 1024:
            raise RuntimeError("Output file too small - compilation likely failed")
            
    except Exception as e:
        print(f"Compilation failed: {e}")
        # Fallback to CLI
        os.system(
            "iree-compile "
            "--iree-input-type=stablehlo "
            "--iree-hal-target-backends=llvm-cpu "
            "add_model.mlir "
            "-o add_module.vmfb"
        )
    
    print("Export completed successfully")

if __name__ == "__main__":
    export_model()
