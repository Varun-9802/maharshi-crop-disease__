# Maharshi cloud deployment

## Current architecture

- Next.js frontend: deploy the `maharshi-main` directory to Vercel (or another Next.js host).
- AI API: deploy `maharshi-ai` using the included `Dockerfile` / `render.yaml`.
- Supabase: keep the existing project, URL, anon key, database and `crop-images` bucket.

## Deploy the AI API to Render

1. Push this project to a private GitHub repository. Do not commit `.env.local`, service-role keys, or other secrets.
2. In Render, create a new Blueprint and select the repository containing `render.yaml`.
3. Render should detect the `maharshi-ai-api` Docker service. Use a plan with enough memory for TensorFlow and model loading (the included Blueprint uses Starter).
4. Wait for deployment, then open `https://YOUR-API.onrender.com/health`.
5. Confirm the response reports `status: healthy`, `model_loaded: true`, `classes: 38`, and `preprocessing: mobilenet_v2`.
6. Copy the HTTPS service origin (without `/health`).

## Deploy the Next.js frontend

1. Import the same repository into Vercel.
2. Set the project Root Directory to `maharshi-main`.
3. Add the existing Supabase environment variables from your local `.env.local` to Vercel Project Settings > Environment Variables. Do not paste them into source code or share them in chat.
4. Add `NEXT_PUBLIC_MAHARSHI_AI_URL` with the HTTPS Render API origin, for example `https://YOUR-API.onrender.com`.
5. Deploy/redeploy the frontend.
6. Test sign-in, upload, prediction, history, image retrieval and weather on the deployed domain.

## Important

- The local `.env.local` is intentionally not included in this archive. Reuse the values from your existing local file in the hosting dashboard.
- Never expose a Supabase service-role key in a `NEXT_PUBLIC_` variable. The browser should use only the anon/publishable key.
- The model file is copied into the Docker image from `maharshi-ai/models`; no model retraining or weight replacement is performed.
- The AI API currently allows cross-origin requests without cookies. Supabase authentication remains handled by the Next.js/Supabase integration.
- The 35% raw-probability threshold only flags uncertain results in the UI; it is not a scientifically calibrated confidence threshold.
- The displayed risk score remains a weather-based prototype estimate. The UI now explains why it can be identical for multiple images under the same weather conditions.
