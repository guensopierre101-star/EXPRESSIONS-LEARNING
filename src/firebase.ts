import { initializeApp } from 'firebase/app';
import {
  GoogleAuthProvider,
  getAuth,
  onAuthStateChanged,
  signInWithPopup,
  signOut,
  type User,
} from 'firebase/auth';
import {
  Timestamp,
  collection,
  deleteDoc,
  deleteField,
  doc,
  getDoc,
  getDocFromServer,
  getDocs,
  getFirestore,
  limit,
  onSnapshot,
  query,
  runTransaction,
  serverTimestamp,
  setDoc,
  updateDoc,
  where,
  writeBatch,
} from 'firebase/firestore';
import firebaseConfig from '../firebase-applet-config.json';

const app = initializeApp(firebaseConfig);
export const FIREBASE_PROJECT_ID: string = firebaseConfig.projectId;
export const db = getFirestore(app, firebaseConfig.firestoreDatabaseId);
export const auth = getAuth(app);
const googleProvider = new GoogleAuthProvider();
googleProvider.setCustomParameters({ prompt: 'select_account' });

export const ADMIN_EMAIL = 'guensopierre101@gmail.com';

export type AccessStatus = 'pending' | 'approved' | 'rejected';

export interface AccessRequestRecord {
  uid: string;
  email: string;
  displayName: string;
  photoURL: string;
  status: AccessStatus;
  reviewedBy: string;
  createdAtMs: number;
  updatedAtMs: number;
}

export function isAdminUser(user: User | null): boolean {
  if (!user || !user.emailVerified || !user.email) return false;
  return user.email.trim().toLowerCase() === ADMIN_EMAIL;
}

export enum OperationType {
  CREATE = 'create',
  UPDATE = 'update',
  DELETE = 'delete',
  LIST = 'list',
  GET = 'get',
  WRITE = 'write',
}

export interface FirestoreErrorInfo {
  error: string;
  operationType: OperationType;
  path: string | null;
  authInfo: {
    userId?: string | null;
    email?: string | null;
    emailVerified?: boolean | null;
    isAnonymous?: boolean | null;
    tenantId?: string | null;
    providerInfo?: {
      providerId?: string | null;
      email?: string | null;
    }[];
  };
}

export function handleFirestoreError(
  error: unknown,
  operationType: OperationType,
  path: string | null
): never {
  const errInfo: FirestoreErrorInfo = {
    error: error instanceof Error ? error.message : String(error),
    authInfo: {
      userId: auth.currentUser?.uid,
      email: auth.currentUser?.email,
      emailVerified: auth.currentUser?.emailVerified,
      isAnonymous: auth.currentUser?.isAnonymous,
      tenantId: auth.currentUser?.tenantId,
      providerInfo:
        auth.currentUser?.providerData?.map((provider) => ({
          providerId: provider.providerId,
          email: provider.email,
        })) || [],
    },
    operationType,
    path,
  };
  console.error('Firestore Error: ', JSON.stringify(errInfo));
  throw new Error(JSON.stringify(errInfo));
}

async function testConnection() {
  try {
    await getDocFromServer(doc(db, 'test', 'connection'));
  } catch (error) {
    if (error instanceof Error && error.message.includes('the client is offline')) {
      console.error('Please check your Firebase configuration.');
    }
  }
}
void testConnection();

export interface PracticeHistoryItem {
  id: string;
  expression: string;
  speaker: string;
  practiceCount: number;
  lastPracticedAtMs: number;
}

export function buildPracticeEntryId(expression: string): string {
  const normalized = expression.trim().replace(/\s+/g, ' ').toLowerCase();
  let h1 = 0x811c9dc5;
  let h2 = 0x9e3779b9;
  for (let i = 0; i < normalized.length; i += 1) {
    const c = normalized.charCodeAt(i);
    h1 ^= c;
    h1 = Math.imul(h1, 0x01000193);
    h2 ^= c + i;
    h2 = Math.imul(h2, 0x85ebca6b);
  }
  const hash = `${(h1 >>> 0).toString(16).padStart(8, '0')}${(h2 >>> 0).toString(16).padStart(8, '0')}`;
  const slug = normalized
    .replace(/[^a-z0-9]+/g, '-')
    .replace(/^-+|-+$/g, '')
    .slice(0, 48);
  return slug ? `${slug}_${hash}` : `expr_${hash}`;
}

export function subscribeAuthState(callback: (user: User | null) => void): () => void {
  return onAuthStateChanged(auth, callback);
}

export async function signInWithGoogle(): Promise<User> {
  const result = await signInWithPopup(auth, googleProvider);
  return result.user;
}

export async function signOutUser(): Promise<void> {
  await signOut(auth);
}

function toMillisSafe(val: unknown): number {
  if (val instanceof Timestamp) return val.toMillis();
  if (val && typeof (val as { toMillis?: () => number }).toMillis === 'function') {
    return Number((val as { toMillis: () => number }).toMillis());
  }
  return Date.now();
}

export async function ensureUserAccessProfile(user: User): Promise<AccessStatus> {
  const docPath = `accessRequests/${user.uid}`;
  const ref = doc(db, 'accessRequests', user.uid);
  const email = (user.email || '').trim().slice(0, 254);
  const displayName = (user.displayName || '').trim().slice(0, 120);
  const photoURL = (user.photoURL || '').trim().slice(0, 500);
  const admin = isAdminUser(user);

  let snap;
  try {
    snap = await getDoc(ref);
  } catch (error) {
    handleFirestoreError(error, OperationType.GET, docPath);
  }

  if (!snap.exists()) {
    const initialStatus: AccessStatus = admin ? 'approved' : 'pending';
    try {
      await setDoc(ref, {
        uid: user.uid,
        email,
        displayName,
        photoURL,
        status: initialStatus,
        reviewedBy: admin ? email || ADMIN_EMAIL : '',
        createdAt: serverTimestamp(),
        updatedAt: serverTimestamp(),
      });
      return initialStatus;
    } catch (error) {
      handleFirestoreError(error, OperationType.CREATE, docPath);
    }
  }

  const data = snap.data();
  const currentStatus: AccessStatus =
    data.status === 'approved' || data.status === 'rejected' ? data.status : 'pending';

  if (admin && currentStatus !== 'approved') {
    try {
      await updateDoc(ref, {
        status: 'approved',
        reviewedBy: email || ADMIN_EMAIL,
        displayName,
        photoURL,
        updatedAt: serverTimestamp(),
      });
      return 'approved';
    } catch (error) {
      handleFirestoreError(error, OperationType.UPDATE, docPath);
    }
  }

  if (data.displayName !== displayName || data.photoURL !== photoURL) {
    try {
      await updateDoc(ref, {
        displayName,
        photoURL,
        updatedAt: serverTimestamp(),
      });
    } catch (error) {
      handleFirestoreError(error, OperationType.UPDATE, docPath);
    }
  }

  return currentStatus;
}

export function subscribeUserAccessStatus(
  uid: string,
  onStatus: (status: AccessStatus | null) => void,
  onError: (err: Error) => void
): () => void {
  const docPath = `accessRequests/${uid}`;
  return onSnapshot(
    doc(db, 'accessRequests', uid),
    (snap) => {
      if (!snap.exists()) {
        onStatus(null);
        return;
      }
      const raw = snap.data().status;
      onStatus(raw === 'approved' || raw === 'rejected' ? raw : 'pending');
    },
    (error) => {
      try {
        handleFirestoreError(error, OperationType.GET, docPath);
      } catch (wrapped) {
        onError(wrapped instanceof Error ? wrapped : new Error('Erreur d’accès Firestore.'));
      }
    }
  );
}

export function subscribeAllAccessRequests(
  onItems: (items: AccessRequestRecord[]) => void,
  onError: (err: Error) => void
): () => void {
  const colPath = 'accessRequests';
  const q = query(collection(db, colPath), limit(100));
  return onSnapshot(
    q,
    (snap) => {
      const records: AccessRequestRecord[] = [];
      snap.forEach((docSnap) => {
        const d = docSnap.data();
        const status: AccessStatus =
          d.status === 'approved' || d.status === 'rejected' ? d.status : 'pending';
        records.push({
          uid: typeof d.uid === 'string' ? d.uid : docSnap.id,
          email: typeof d.email === 'string' ? d.email : '',
          displayName: typeof d.displayName === 'string' ? d.displayName : '',
          photoURL: typeof d.photoURL === 'string' ? d.photoURL : '',
          status,
          reviewedBy: typeof d.reviewedBy === 'string' ? d.reviewedBy : '',
          createdAtMs: toMillisSafe(d.createdAt),
          updatedAtMs: toMillisSafe(d.updatedAt),
        });
      });
      const rank: Record<AccessStatus, number> = {
        pending: 0,
        approved: 1,
        rejected: 2,
      };
      records.sort((a, b) => {
        if (rank[a.status] !== rank[b.status]) {
          return rank[a.status] - rank[b.status];
        }
        return b.updatedAtMs - a.updatedAtMs;
      });
      onItems(records);
    },
    (error) => {
      try {
        handleFirestoreError(error, OperationType.LIST, colPath);
      } catch (wrapped) {
        onError(wrapped instanceof Error ? wrapped : new Error('Erreur de chargement admin.'));
      }
    }
  );
}

export async function updateUserAccessStatus(
  targetUid: string,
  status: AccessStatus,
  adminEmail: string
): Promise<void> {
  const docPath = `accessRequests/${targetUid}`;
  try {
    await updateDoc(doc(db, 'accessRequests', targetUid), {
      status,
      reviewedBy: adminEmail.trim().slice(0, 254) || ADMIN_EMAIL,
      updatedAt: serverTimestamp(),
    });
  } catch (error) {
    handleFirestoreError(error, OperationType.UPDATE, docPath);
  }
}

export async function deleteAccessRequestRecord(targetUid: string): Promise<void> {
  const docPath = `accessRequests/${targetUid}`;
  try {
    await deleteDoc(doc(db, 'accessRequests', targetUid));
  } catch (error) {
    handleFirestoreError(error, OperationType.DELETE, docPath);
  }
}

export async function loadCloudPracticeHistory(uid: string): Promise<PracticeHistoryItem[]> {
  const colPath = `users/${uid}/practiceHistory`;
  try {
    const q = query(
      collection(db, colPath),
      where('ownerId', '==', uid),
      limit(50)
    );
    const snap = await getDocs(q);
    const items: PracticeHistoryItem[] = [];
    snap.forEach((docSnap) => {
      const data = docSnap.data();
      if (typeof data.expression === 'string' && data.expression.trim().length > 0) {
        const ts = data.lastPracticedAt;
        const lastMs =
          ts instanceof Timestamp
            ? ts.toMillis()
            : typeof ts?.toMillis === 'function'
              ? Number(ts.toMillis())
              : Date.now();
        items.push({
          id: docSnap.id,
          expression: data.expression,
          speaker: typeof data.speaker === 'string' ? data.speaker : 'flux-haley-en',
          practiceCount:
            typeof data.practiceCount === 'number' && data.practiceCount >= 1
              ? Math.floor(data.practiceCount)
              : 1,
          lastPracticedAtMs: lastMs,
        });
      }
    });
    items.sort((a, b) => b.lastPracticedAtMs - a.lastPracticedAtMs);
    return items;
  } catch (error) {
    handleFirestoreError(error, OperationType.LIST, colPath);
  }
}

function sanitizePracticeCount(value: unknown): number {
  const num = Number(value);
  if (!Number.isFinite(num)) return 1;
  return Math.max(1, Math.min(100000, Math.floor(num)));
}

const activeHistorySyncs = new Map<string, Promise<void>>();

export async function recordCloudPractice(
  uid: string,
  expression: string,
  speaker: string
): Promise<void> {
  if (!auth.currentUser || auth.currentUser.uid !== uid) return;
  const cleanExpr = expression.trim().replace(/\s+/g, ' ').slice(0, 240);
  const cleanSpeaker =
    (typeof speaker === 'string' ? speaker.trim() : '').slice(0, 64) || 'flux-haley-en';
  if (!cleanExpr) return;

  const entryId = buildPracticeEntryId(cleanExpr);
  const docPath = `users/${uid}/practiceHistory/${entryId}`;
  const docRef = doc(db, 'users', uid, 'practiceHistory', entryId);

  try {
    await runTransaction(db, async (tx) => {
      const existingSnap = await tx.get(docRef);
      if (existingSnap.exists()) {
        const currentCount = sanitizePracticeCount(existingSnap.data().practiceCount);
        const nextCount = Math.min(100000, currentCount + 1);
        tx.update(docRef, {
          speaker: cleanSpeaker,
          practiceCount: nextCount,
          lastPracticedAt: serverTimestamp(),
        });
      } else {
        tx.set(docRef, {
          ownerId: uid,
          expression: cleanExpr,
          speaker: cleanSpeaker,
          practiceCount: 1,
          createdAt: serverTimestamp(),
          lastPracticedAt: serverTimestamp(),
        });
      }
    });
  } catch (error) {
    handleFirestoreError(error, OperationType.WRITE, docPath);
  }
}

export async function syncLocalHistoryToCloud(
  uid: string,
  localItems: PracticeHistoryItem[]
): Promise<void> {
  if (localItems.length === 0) return;
  if (!auth.currentUser || auth.currentUser.uid !== uid) return;

  const inFlight = activeHistorySyncs.get(uid);
  if (inFlight) return inFlight;

  const task = (async () => {
    const colPath = `users/${uid}/practiceHistory`;
    let existingIds = new Set<string>();
    try {
      const q = query(collection(db, colPath), where('ownerId', '==', uid), limit(50));
      const snap = await getDocs(q);
      existingIds = new Set(snap.docs.map((d) => d.id));
    } catch (error) {
      handleFirestoreError(error, OperationType.LIST, colPath);
    }

    const candidates = new Map<
      string,
      { cleanExpr: string; cleanSpeaker: string; count: number }
    >();
    for (const item of localItems) {
      if (!item || typeof item.expression !== 'string') continue;
      const cleanExpr = item.expression.trim().replace(/\s+/g, ' ').slice(0, 240);
      if (!cleanExpr) continue;
      const entryId = buildPracticeEntryId(cleanExpr);
      if (existingIds.has(entryId)) continue;
      const cleanSpeaker =
        (typeof item.speaker === 'string' ? item.speaker.trim() : '').slice(0, 64) ||
        'flux-haley-en';
      const count = sanitizePracticeCount(item.practiceCount);
      const prev = candidates.get(entryId);
      if (prev) {
        prev.count = Math.max(prev.count, count);
        prev.cleanSpeaker = cleanSpeaker;
      } else if (candidates.size < 20) {
        candidates.set(entryId, { cleanExpr, cleanSpeaker, count });
      }
    }

    if (candidates.size === 0) return;

    for (const [entryId, entry] of candidates) {
      const docPath = `${colPath}/${entryId}`;
      const docRef = doc(db, 'users', uid, 'practiceHistory', entryId);
      try {
        await runTransaction(db, async (tx) => {
          const existingSnap = await tx.get(docRef);
          if (!existingSnap.exists()) {
            tx.set(docRef, {
              ownerId: uid,
              expression: entry.cleanExpr,
              speaker: entry.cleanSpeaker,
              practiceCount: entry.count,
              createdAt: serverTimestamp(),
              lastPracticedAt: serverTimestamp(),
            });
            return;
          }
          const existingCount = sanitizePracticeCount(existingSnap.data().practiceCount);
          if (entry.count > existingCount) {
            tx.update(docRef, {
              speaker: entry.cleanSpeaker,
              practiceCount: entry.count,
              lastPracticedAt: serverTimestamp(),
            });
          }
        });
      } catch (error) {
        handleFirestoreError(error, OperationType.WRITE, docPath);
      }
    }
  })();

  activeHistorySyncs.set(uid, task);
  try {
    await task;
  } finally {
    if (activeHistorySyncs.get(uid) === task) {
      activeHistorySyncs.delete(uid);
    }
  }
}

export async function deleteCloudPracticeEntry(uid: string, entryId: string): Promise<void> {
  const docPath = `users/${uid}/practiceHistory/${entryId}`;
  try {
    await deleteDoc(doc(db, 'users', uid, 'practiceHistory', entryId));
  } catch (error) {
    handleFirestoreError(error, OperationType.DELETE, docPath);
  }
}

export async function clearCloudPracticeHistory(uid: string, entryIds: string[]): Promise<void> {
  if (entryIds.length === 0) return;
  const colPath = `users/${uid}/practiceHistory`;
  try {
    const batch = writeBatch(db);
    for (const id of entryIds.slice(0, 50)) {
      batch.delete(doc(db, 'users', uid, 'practiceHistory', id));
    }
    await batch.commit();
  } catch (error) {
    handleFirestoreError(error, OperationType.DELETE, colPath);
  }
}

export type ApiKeyService = 'gemini' | 'groq';
export type UserApiKeys = Partial<Record<ApiKeyService, string>>;

const API_KEY_SERVICES: ApiKeyService[] = ['gemini', 'groq'];

export async function loadUserApiKeys(uid: string): Promise<UserApiKeys> {
  const snap = await getDoc(doc(db, 'users', uid, 'settings', 'apiKeys'));
  if (!snap.exists()) return {};
  const data = snap.data() as Record<string, unknown>;
  const keys: UserApiKeys = {};
  for (const service of API_KEY_SERVICES) {
    const value = data[service];
    if (typeof value === 'string' && value.trim()) keys[service] = value.trim();
  }
  return keys;
}

export async function saveUserApiKeys(uid: string, keys: UserApiKeys): Promise<void> {
  const payload: Record<string, unknown> = {
    ownerId: uid,
    updatedAt: serverTimestamp(),
  };
  for (const service of API_KEY_SERVICES) {
    const value = (keys[service] || '').trim();
    payload[service] = value ? value.slice(0, 400) : deleteField();
  }
  await setDoc(doc(db, 'users', uid, 'settings', 'apiKeys'), payload, { merge: true });
}

export async function loadDeepgramApiKey(uid: string): Promise<string> {
  const snap = await getDoc(doc(db, 'users', uid, 'settings', 'apiKeys'));
  if (!snap.exists()) return '';
  const value = (snap.data() as Record<string, unknown>).deepgram;
  return typeof value === 'string' && value.trim() ? value.trim() : '';
}

export async function saveDeepgramApiKey(uid: string, key: string): Promise<void> {
  const trimmed = key.trim();
  const payload: Record<string, unknown> = {
    ownerId: uid,
    updatedAt: serverTimestamp(),
    deepgram: trimmed ? trimmed.slice(0, 400) : deleteField(),
  };
  await setDoc(doc(db, 'users', uid, 'settings', 'apiKeys'), payload, { merge: true });
}
