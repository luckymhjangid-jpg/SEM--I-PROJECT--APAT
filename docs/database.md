# Local MySQL setup

Use an empty development database. The following example uses the uppercase table names queried by the API so it also works on systems with case-sensitive table names. For an existing installation, compare the schema first and preserve the existing data.

Run the following once as a MySQL administrator on a new installation.

```sql
CREATE DATABASE APAT_DB CHARACTER SET utf8mb4;
USE APAT_DB;

CREATE TABLE USERS (
    ID BIGINT UNSIGNED AUTO_INCREMENT PRIMARY KEY,
    USERNAME VARCHAR(255) NOT NULL UNIQUE,
    EMAIL VARCHAR(255) NOT NULL UNIQUE,
    PASSWORD_HASH VARCHAR(255) NOT NULL,
    RESET_CODE VARCHAR(255),
    RESET_EXPIRES_AT DATETIME
);

CREATE TABLE SCANS (
    SCAN_ID BIGINT UNSIGNED AUTO_INCREMENT PRIMARY KEY,
    USER_ID BIGINT UNSIGNED NOT NULL,
    SHA256_HASH CHAR(64) NOT NULL,
    FILENAME VARCHAR(255) NOT NULL,
    IMAGE_FORMAT VARCHAR(16) NOT NULL,
    DIMENSIONS VARCHAR(32) NOT NULL,
    FILE_SIZE_KB DECIMAL(12,2) NOT NULL,
    UNIQUE (USER_ID, SHA256_HASH),
    FOREIGN KEY (USER_ID) REFERENCES USERS(ID)
);
```

Create the local account `apat_local` in MySQL with a private password. Grant it the permissions used by the application.

```sql
GRANT SELECT, INSERT, UPDATE (PASSWORD_HASH, RESET_CODE, RESET_EXPIRES_AT)
ON APAT_DB.USERS TO 'apat_local'@'localhost';
GRANT SELECT, INSERT ON APAT_DB.SCANS TO 'apat_local'@'localhost';
```

Copy the account settings into your local `.env` and start the server using the [README](../README.md). Register a disposable account, sign in and upload a small PNG to verify both tables. The health endpoint alone does not exercise MySQL.
