# Laravel -> Python -> Flutter Integration

This project can be used as a recommendation microservice behind Laravel.

## API contract for your requirement

If you want Laravel to send only the user ID and get recommendations as JSON, use:

- `POST /api/v1/recommend-from-user-id`

Request JSON:

```json
{
    "user_id": "123",
    "top_n": 8
}
```

Response JSON:

```json
{
    "user_id": "123",
    "personalized": true,
    "reason": "personalized_from_user_profile",
    "recommendations": [
        {
            "title": "Book Name",
            "category": "Fiction",
            "genre": "Mystery",
            "tags": "Fiction, Mystery",
            "similarity_score": 0.9123,
            "popularity_score": 0.7341,
            "final_score": 0.8612,
            "views": 512
        }
    ]
}
```

When user history does not exist yet, response is still JSON and uses:
- `"personalized": false`
- `"reason": "cold_start_popularity_fallback"`

## 1) Python service configuration

Set environment variables before starting `realtime_book_api.py`:

- `BOOK_API_INTERNAL_KEY`: shared secret that Laravel sends in `x-internal-api-key`
- `ALLOWED_ORIGINS`: comma-separated origins for browser clients (for example `https://api.example.com,https://admin.example.com`)
- `SERVICE_VERSION`: optional version string for `/api/v1/meta`

PowerShell example:

```powershell
$env:BOOK_API_INTERNAL_KEY = "change-me"
$env:ALLOWED_ORIGINS = "*"
$env:SERVICE_VERSION = "1.0.0"
C:/Users/satvi/AppData/Local/Programs/Python/Python312/python.exe realtime_book_api.py
```

## 2) Laravel backend call to Python

In Laravel `.env`:

```env
BOOK_AI_BASE_URL=http://127.0.0.1:8001
BOOK_AI_INTERNAL_KEY=change-me
```

Create a service class:

```php
<?php

namespace App\Services;

use Illuminate\Support\Facades\Http;

class BookAiService
{
    public function recommendFromUserId(string $userId, int $topN = 8): array
    {
        $response = Http::timeout(15)
            ->acceptJson()
            ->withHeaders([
                'x-internal-api-key' => config('services.book_ai.internal_key'),
            ])
            ->post(config('services.book_ai.base_url') . '/api/v1/recommend-from-user-id', [
                'user_id' => $userId,
                'top_n' => $topN,
            ]);

        $response->throw();
        return $response->json();
    }

    public function recommendForUser(string $userId, string $bookTitle, int $topN = 8): array
    {
        $response = Http::timeout(15)
            ->acceptJson()
            ->withHeaders([
                'x-internal-api-key' => config('services.book_ai.internal_key'),
            ])
            ->post(config('services.book_ai.base_url') . '/api/v1/recommend-for-user', [
                'user_id' => $userId,
                'browsed_book' => $bookTitle,
                'top_n' => $topN,
            ]);

        $response->throw();
        return $response->json();
    }
}
```

In `config/services.php`:

```php
'book_ai' => [
    'base_url' => env('BOOK_AI_BASE_URL', 'http://127.0.0.1:8001'),
    'internal_key' => env('BOOK_AI_INTERNAL_KEY'),
],
```

Controller endpoint for Flutter:

```php
public function recommendations(Request $request, BookAiService $ai)
{
    $data = $request->validate([
        'top_n' => ['nullable', 'integer', 'min:1', 'max:20'],
    ]);

    $result = $ai->recommendFromUserId((string) $request->user()->id, $data['top_n'] ?? 8);

    return response()->json([
        'status' => 'ok',
        'data' => $result,
    ]);
}
```

## 3) Flutter app calls Laravel only

Flutter should call your Laravel endpoint, not Python directly.

```dart
final response = await dio.post(
  '/api/recommendations',
  data: {
    'book_title': selectedBook,
    'top_n': 8,
  },
  options: Options(headers: {
    'Authorization': 'Bearer $token',
    'Accept': 'application/json',
  }),
);

final items = (response.data['data']['recommendations'] as List)
    .map((e) => Recommendation.fromJson(e))
    .toList();
```

## 4) Health check

- Public liveness: `GET /healthz`
- Service metadata: `GET /api/v1/meta`

Use these in Laravel scheduler/monitoring to fail fast if Python is down.
