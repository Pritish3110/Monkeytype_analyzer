import React, { useCallback, useState } from 'react';
import { useDropzone } from 'react-dropzone';
import { motion } from 'framer-motion';
import { CloudArrowUpIcon, DocumentIcon } from '@heroicons/react/24/outline';
import toast from 'react-hot-toast';
import axios from 'axios';

interface FileUploadProps {
  onUploadSuccess?: (data: any) => void;
  onUploadStart?: () => void;
}

const FileUpload: React.FC<FileUploadProps> = ({ onUploadSuccess, onUploadStart }) => {
  const [isUploading, setIsUploading] = useState(false);
  const [uploadProgress, setUploadProgress] = useState(0);

  const handleUpload = useCallback(async (file: File) => {
    setIsUploading(true);
    setUploadProgress(0);
    onUploadStart?.();

    const formData = new FormData();
    formData.append('file', file);

    try {
      const response = await axios.post('/api/v1/upload', formData, {
        headers: { 'Content-Type': 'multipart/form-data' },
        onUploadProgress: (progressEvent) => {
          const progress = progressEvent.total
            ? Math.round((progressEvent.loaded * 100) / progressEvent.total)
            : 0;
          setUploadProgress(progress);
        },
      });

      toast.success('File uploaded and model trained successfully!');
      onUploadSuccess?.(response.data);
    } catch (error: any) {
      const errorMessage = error.response?.data?.detail || 'Upload failed. Please try again.';
      toast.error(errorMessage);
      console.error('Upload error:', error);
    } finally {
      setIsUploading(false);
      setUploadProgress(0);
    }
  }, [onUploadStart, onUploadSuccess]);

  const onDrop = useCallback(
    (acceptedFiles: File[]) => {
      if (acceptedFiles.length > 0) {
        const file = acceptedFiles[0];
        const allowedTypes = ['.csv', '.xlsx', '.xls'];
        const fileExtension = '.' + file.name.split('.').pop()?.toLowerCase();

        if (!allowedTypes.includes(fileExtension)) {
          toast.error('Please upload a CSV or Excel file (.csv, .xlsx, .xls)');
          return;
        }

        const maxSize = 10 * 1024 * 1024;
        if (file.size > maxSize) {
          toast.error('File size must be less than 10MB');
          return;
        }

        handleUpload(file);
      }
    },
    [handleUpload] // ✅ include handleUpload
  );

  const { getRootProps, getInputProps, isDragActive } = useDropzone({
    onDrop,
    accept: {
      'text/csv': ['.csv'],
      'application/vnd.ms-excel': ['.xls'],
      'application/vnd.openxmlformats-officedocument.spreadsheetml.sheet': ['.xlsx'],
    },
    multiple: false,
    disabled: isUploading,
  });

  return (
    <motion.div initial={{ opacity: 0, y: 20 }} animate={{ opacity: 1, y: 0 }} className="w-full">
      <div
        {...getRootProps()}
        className={`dropzone relative overflow-hidden ${
          isDragActive ? 'dragover' : ''
        } ${isUploading ? 'opacity-50 cursor-not-allowed' : ''}`}
      >
        <input {...getInputProps()} />

        {isUploading && (
          <div className="absolute inset-0 bg-white/90 flex items-center justify-center z-10">
            <div className="text-center">
              <div className="spinner mx-auto mb-4"></div>
              <p className="text-gray-600 mb-2">Uploading and processing...</p>
              <div className="w-48 bg-gray-200 rounded-full h-2">
                <div
                  className="bg-primary-600 h-2 rounded-full transition-all duration-300"
                  style={{ width: `${uploadProgress}%` }}
                />
              </div>
              <p className="text-sm text-gray-500 mt-2">{uploadProgress}%</p>
            </div>
          </div>
        )}

        <div className="flex flex-col items-center justify-center py-8">
          <motion.div
            animate={{ y: isDragActive ? -5 : 0, scale: isDragActive ? 1.05 : 1 }}
            transition={{ duration: 0.2 }}
          >
            <CloudArrowUpIcon className="h-16 w-16 text-gray-400 mb-4" />
          </motion.div>

          <h3 className="text-lg font-semibold text-gray-900 mb-2">
            {isDragActive ? 'Drop your file here' : 'Upload your Monkeytype data'}
          </h3>

          <p className="text-gray-600 mb-4 text-center">
            Drag and drop your CSV or Excel file, or click to browse
          </p>

          <div className="flex items-center space-x-2 text-sm text-gray-500">
            <DocumentIcon className="h-4 w-4" />
            <span>Supported: .csv, .xlsx, .xls (max 10MB)</span>
          </div>
        </div>
      </div>

      <div className="mt-4 text-sm text-gray-600">
        <p className="mb-2">
          <strong>Expected format:</strong>
        </p>
        <ul className="list-disc list-inside space-y-1 text-xs">
          <li>
            <strong>timestamp:</strong> Date and time of typing session
          </li>
          <li>
            <strong>wpm:</strong> Words per minute achieved
          </li>
          <li>
            <strong>accuracy:</strong> Accuracy percentage (0-100)
          </li>
          <li>
            <strong>errors:</strong> Number of errors made
          </li>
          <li>
            <strong>test_duration:</strong> Duration in seconds (optional)
          </li>
        </ul>
      </div>
    </motion.div>
  );
};

export default FileUpload;
