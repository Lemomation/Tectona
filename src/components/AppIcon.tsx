import React from 'react';

interface AppIconProps {
  className?: string;
}

export const AppIcon: React.FC<AppIconProps> = ({ className = 'h-9 w-9' }) => (
  <svg
    xmlns="http://www.w3.org/2000/svg"
    viewBox="0 0 256 256"
    fill="none"
    className={className}
    aria-hidden="true"
  >
    <circle cx="128" cy="128" r="110" fill="#154759" stroke="#4992A4" strokeWidth="5.5" />
    <ellipse cx="128" cy="126" rx="92" ry="66" fill="#27697D" />
    <path
      d="M 26 131 A 102 102 0 0 0 230 131 A 118.7 118.7 0 0 1 26 131 Z"
      fill="#A7EFFF"
    />
    <polygon
      points="106,89 111.5,106.5 129,112 111.5,117.5 106,135 100.5,117.5 83,112 100.5,106.5"
      fill="#D6DFE6"
    />
    <polygon
      points="154,85.5 158,98 170.5,102 158,106 154,118.5 150,106 137.5,102 150,98"
      fill="#D6DFE6"
    />
  </svg>
);
