import { useCallback } from 'react'
import { useDropzone } from 'react-dropzone'
import { Upload, X } from 'lucide-react'
import { useStore } from '../../store/useStore'

export default function UploadZone() {
  const { setFile, previewUrl, reset } = useStore()

  const onDrop = useCallback((accepted) => {
    if (accepted[0]) setFile(accepted[0])
  }, [setFile])

  const { getRootProps, getInputProps, isDragActive } = useDropzone({
    onDrop,
    accept: { 'image/*': ['.jpg', '.jpeg', '.png', '.bmp', '.webp'] },
    maxFiles: 1,
  })

  if (previewUrl) {
    return (
      <div className="relative rounded-2xl overflow-hidden bg-black">
        <img src={previewUrl} alt="Selected image" className="w-full max-h-72 object-contain" />
        <button
          onClick={reset}
          aria-label="Remove image"
          className="absolute top-3 right-3 grid place-items-center w-8 h-8 rounded-full bg-black/50 backdrop-blur-md text-white transition active:scale-95 hover:bg-black/70"
        >
          <X size={16} />
        </button>
      </div>
    )
  }

  return (
    <div
      {...getRootProps()}
      className={`rounded-2xl py-12 px-6 text-center cursor-pointer transition duration-200 ease-spring
        ${isDragActive ? 'bg-accent/10 ring-2 ring-accent' : 'bg-hairline/[0.04] hover:bg-hairline/[0.07]'}`}
    >
      <input {...getInputProps()} />
      <span className="mx-auto mb-4 grid place-items-center w-14 h-14 rounded-full bg-accent/15 text-accent">
        <Upload size={26} />
      </span>
      <p className="text-[17px] font-semibold">Drop an image</p>
      <p className="caption mt-1">or click to choose one. JPEG, PNG, BMP or WebP.</p>
    </div>
  )
}
